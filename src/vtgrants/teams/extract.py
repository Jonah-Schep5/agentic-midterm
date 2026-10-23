"""Structured requirement extraction (R17, R34).

The solicitation is rendered into one canonical document. Each extractor returns a
`RequirementSet` whose fields cite a span of that document; code checks every span. Two
extractions from different model families are compared field by field in code and merged
conservatively; disagreements are shown to the user at the confirmation step.

Without an LLM, a deterministic rules extractor (structured grants.gov fields, the existing
eligibility parsers, and corpus-anchored key phrases) stands in, and the missing second
extractor is reported as a degradation rather than hidden.
"""
from __future__ import annotations

import logging
import math
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache

from pydantic import Field

from ..eligibility import parse_career_stage, parse_limited_submission
from ..embed import research_focus
from ..keywords import _sing  # theories -> theory, so both extractors' phrasings meet
from .llm import LLM, BudgetExceeded, untrusted
from .schemas import Cited, Competency, Disagreement, Extraction, RequirementSet

log = logging.getLogger(__name__)

PROMPT_VERSION = "extract-v5"


# ------------------------------------------------------------------ the canonical document
def _money(v) -> str:
    return f"${v:,.0f}" if v else "not stated"


def solicitation_document(rec: dict) -> str:
    lines = [
        f"Title: {rec['title']}",
        f"Opportunity number: {rec['number']} (version {rec['version']})",
        f"Agency: {rec.get('agency') or rec.get('agency_code') or 'not stated'}",
        f"Program: {rec.get('program') or 'not stated'}",
        f"Close date: {rec.get('close_date') or rec.get('close_date_text') or 'not stated'}",
        f"Award ceiling: {_money(rec.get('award_ceiling'))}",
        f"Award floor: {_money(rec.get('award_floor'))}",
        f"Estimated total program funding: {_money(rec.get('estimated_funding'))}",
        f"Expected number of awards: {rec.get('num_awards') or 'not stated'}",
        f"Cost sharing required: {'Yes' if rec.get('cost_sharing') else 'No'}",
        "", "Eligibility:", rec.get("eligibility_text") or "not stated",
        "", "Description:", rec.get("description") or "",
    ]
    if rec.get("full_text"):  # scope and eligibility sections of the full announcement (fulltext.py)
        lines += ["", f"Full announcement ({rec.get('full_text_source') or 'agency document'}), scope and "
                      "eligibility sections:", rec["full_text"]]
    # grants.gov text sometimes carries U+FFFD from a bad upstream decode; it is noise, not content
    return "\n".join(lines).replace("�", "")


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def span_in(span: str, text: str) -> bool:
    """Verbatim up to whitespace, curly quotes and case. Empty spans never verify."""
    n = _norm(span or "")
    return len(n) >= 3 and n in _norm(text or "")


def line_span(doc: str, prefix: str) -> str:
    for ln in doc.splitlines():
        if ln.startswith(prefix):
            return ln
    return ""


# ------------------------------------------------------------------ corpus-anchored key phrases
BOILERPLATE = set("""proposal proposals program programs research award awards funding fund investigator investigators
project projects support activities activity applicant applicants application applications institution
institutions broader impacts intellectual merit solicitation nsf nih agency deadline submission budget
directorate division office science scientific new including include includes provide provides develop
development area areas field fields work years year community communities national federal opportunity
opportunities principal pi pis center centers student students training education interdisciplinary team
teams availability review policy lifetime recognition outcome outcomes implementation united states us
other others virginia tech polytechnic university universities underrepresented under-represented
group groups lesson lessons plans participation outreach k-12 workshop workshops""".split())
EDGE_STOP = set("a an and the of for to in on with by from at as or its their this that these".split())


GENERIC = set("""method theory structure function system propertie property organization technology academic
selection leadership combination knowledge economy engineering other review contact methodologie methodology
earth physic physics biology chemistry mathematic mathematics statistic statistics circuit circuits brain rapid
learning undergraduate computational process processe impact quality design framework approach tool tools
application performance analysis evaluation model modeling simulation experiment experiments data
issue issues component components convergence hardware prototype prototypes array arrays assessment control
survey surveys capacity defense material materials effect effects role problem problems order""".split())


@lru_cache(maxsize=4)
def corpus_vocab(db_path: str) -> tuple[dict[str, int], int]:
    """Document frequency of uni/bigrams over faculty publication titles + keywords."""
    from sklearn.feature_extraction.text import CountVectorizer
    con = sqlite3.connect(db_path)
    docs = [f"{t or ''}. {k or ''}" for t, k in con.execute(
        "SELECT DISTINCT p.title, p.author_keywords FROM publication p JOIN authorship a USING (pub_id) "
        "WHERE a.faculty_id IS NOT NULL")]
    con.close()
    if not docs:
        return {}, 0
    cv = CountVectorizer(ngram_range=(1, 2), stop_words="english", min_df=2, binary=True,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
    X = cv.fit_transform(docs)
    df = X.sum(axis=0).A1
    return {t: int(df[i]) for t, i in cv.vocabulary_.items()}, len(docs)


def key_phrases(text: str, vocab: dict[str, int], n_docs: int, k: int = 6) -> list[str]:
    from sklearn.feature_extraction.text import CountVectorizer
    if not text.strip() or not n_docs:
        return []
    cv = CountVectorizer(ngram_range=(1, 2), stop_words="english",
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
    tf = cv.fit_transform([text]).toarray()[0]
    scored = []
    for term, i in cv.vocabulary_.items():
        toks = term.split()
        df = vocab.get(term, 0)
        boiler = any(t in BOILERPLATE or _sing(t) in BOILERPLATE for t in toks)
        generic = len(toks) == 1 and (toks[0] in GENERIC or _sing(toks[0]) in GENERIC)
        if df < 2 or df > 0.05 * n_docs or boiler or generic:
            continue
        bonus = 1.6 if len(toks) == 2 else 1.0
        scored.append((tf[i] * math.log(n_docs / df) * bonus, term))
    out: list[str] = []
    for _, term in sorted(scored, key=lambda x: (-x[0], x[1])):
        if any(term in o or o in term for o in out):
            continue
        out.append(term)
        if len(out) >= k:
            break
    return out


_TOK = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")


@lru_cache(maxsize=4)
def keyword_vocab(db_path: str) -> tuple[dict[str, int], int]:
    """Author-keyword phrases (1-4 words, singularized) -> number of faculty publications using them.
    Author keywords are noun phrases chosen by researchers, so a solicitation phrase that matches
    one names a research area rather than proposal boilerplate."""
    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT DISTINCT p.pub_id, p.author_keywords FROM publication p JOIN authorship a USING (pub_id) "
                       "WHERE a.faculty_id IS NOT NULL AND p.author_keywords IS NOT NULL").fetchall()
    con.close()
    df: dict[str, int] = {}
    for _, kw in rows:
        seen = set()
        for k in re.split(r";", kw or ""):
            toks = [_sing(t.lower()) for t in _TOK.findall(k)]
            if 1 <= len(toks) <= 4 and len(" ".join(toks)) >= 4:
                seen.add(" ".join(toks))
        for k in seen:
            df[k] = df.get(k, 0) + 1
    return df, len(rows)


def _in_outreach_sentence(text: str, pos: int) -> bool:
    """Broader-impacts / education sentences name activities, not the research expertise needed."""
    from ..genre import EDU_TERMS
    a = max(text.rfind(". ", 0, pos), text.rfind("\n", 0, pos)) + 1
    b = min([x for x in (text.find(". ", pos), text.find("\n", pos)) if x >= 0] or [len(text)])
    return len(EDU_TERMS.findall(text[a:b])) >= 2


def keyword_phrases(text: str, vocab: dict[str, int], n_docs: int, k: int = 6) -> list[str]:
    toks = [(m.group(0), _sing(m.group(0).lower()), m.start(), m.end()) for m in _TOK.finditer(text)]
    found: dict[str, tuple[int, str]] = {}  # key -> (count, first surface form)
    for n in (4, 3, 2, 1):
        for i in range(len(toks) - n + 1):
            seg = toks[i:i + n]
            key = " ".join(t[1] for t in seg)
            joined = all(re.fullmatch(r"[ \-]+", text[a[3]:b[2]]) for a, b in zip(seg, seg[1:]))
            if (joined and key in vocab and not any(t[1] in BOILERPLATE for t in seg)
                    and seg[0][1] not in EDGE_STOP and seg[-1][1] not in EDGE_STOP
                    and not _in_outreach_sentence(text, seg[0][2])):
                c, surf = found.get(key, (0, text[seg[0][2]:seg[-1][3]]))
                found[key] = (c + 1, surf)
    scored = []
    for key, (c, surf) in found.items():
        df = vocab[key]
        words = key.split()
        if df > 0.03 * n_docs or len(key) < 5 or (len(words) == 1 and (key in GENERIC or key in
                                                                       {_sing(g) for g in GENERIC} or df < 3)):
            continue
        shape = 0.5 if len(words) == 1 else float(len(words))  # multiword research phrases first
        scored.append(((1 + math.log(c)) * math.log(n_docs / df) * shape, key, surf))
    out: list[tuple[str, str]] = []
    for _, key, surf in sorted(scored, key=lambda x: (-x[0], x[1])):
        kt = set(key.split())
        if any(kt <= set(o.split()) or set(o.split()) <= kt for o, _ in out):
            continue
        out.append((key, surf))
        if len(out) >= k:
            break
    return [surf for _, surf in out]


def sentence_with(doc: str, phrase: str, start_at: int = 0, max_len: int = 300) -> str:
    """The sentence (verbatim substring of doc) that contains phrase, clipped to max_len."""
    pat = re.compile(r"\b" + r"\W+".join(map(re.escape, phrase.split())) + r"\b", re.I)
    m = pat.search(doc, start_at) or pat.search(doc)
    if not m:
        return ""
    a = max(doc.rfind(". ", 0, m.start()) + 2, doc.rfind("\n", 0, m.start()) + 1, 0)
    b_candidates = [x for x in (doc.find(". ", m.end()), doc.find("\n", m.end())) if x >= 0]
    b = min(b_candidates) + 1 if b_candidates else len(doc)
    if b - a > max_len:
        a = max(a, m.start() - max_len // 2)
        b = min(b, a + max_len)
        # clipped mid-sentence: snap both ends outward to whole words, never cutting the phrase
        while a > 0 and doc[a - 1].isalnum() and doc[a].isalnum():
            a -= 1
        while b < len(doc) and doc[b - 1].isalnum() and doc[b].isalnum():
            b += 1
    return doc[a:b].strip()


# ------------------------------------------------------------------ extractors
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10}
PERSONNEL_RE = re.compile(
    r"(no more than|up to|a maximum of|limited to|maximum of|not exceed)\s+(\w+)\s+"
    r"(senior personnel|co-?PIs?|co-?principal investigators|investigators|PIs?(/co-PIs)?)", re.I)
SINGLE_PI_RE = re.compile(r"co-?(PIs?|principal investigators?) (are|is) not (permitted|allowed)|"
                          r"single[- ]investigator (award|proposal)s? only", re.I)


def rules_extract(rec: dict, doc: str, db_path: str | None) -> RequirementSet:
    rs = RequirementSet()
    rs.topic_areas = [Cited(value=rec["title"], span=line_span(doc, "Title:"))]
    for prog in [p.strip() for p in (rec.get("program") or "").split(";") if p.strip()]:
        rs.topic_areas.append(Cited(value=prog, span=prog))
    focus = research_focus(rec.get("description"))
    desc_at = doc.find("Description:")
    phrases: list[str] = []
    if db_path:
        kv, kn = keyword_vocab(db_path)
        phrases = keyword_phrases(f"{rec['title']}. {focus}", kv, kn)
        if len(phrases) < 2:  # thin keyword match: fall back to corpus-anchored n-grams
            vocab, n = corpus_vocab(db_path)
            phrases += [p for p in key_phrases(f"{rec['title']}. {focus}", vocab, n) if p not in phrases]
            phrases = phrases[:6]
    for phrase in phrases:
        span = sentence_with(doc, phrase, desc_at if desc_at > 0 else 0)
        rs.competencies.append(Competency(name=phrase, description=f"expertise in {phrase}", span=span))
    text = " ".join(x for x in (rec["title"], rec.get("description"), rec.get("eligibility_text")) if x)
    cs = parse_career_stage(text, rec["title"])
    if cs:
        import json
        c = json.loads(cs)
        quoted = re.search(r'"(.+)"', c["basis"])
        rs.pi_eligibility = Cited(value=c["basis"], span=quoted.group(1) if quoted else rec["title"])
    ls, note = parse_limited_submission(text)
    rs.limited_submission = Cited(value=ls, span=note or "")
    rs.cost_share = Cited(value=bool(rec.get("cost_sharing")), span=line_span(doc, "Cost sharing required:"))
    if rec.get("award_ceiling"):
        rs.budget_ceiling = Cited(value=float(rec["award_ceiling"]), span=line_span(doc, "Award ceiling:"))
    if rec.get("close_date"):
        rs.deadline = Cited(value=rec["close_date"], span=line_span(doc, "Close date:"))
    m = PERSONNEL_RE.search(doc)
    if m and (m.group(2).isdigit() or m.group(2).lower() in _WORDNUM):
        v = int(m.group(2)) if m.group(2).isdigit() else _WORDNUM[m.group(2).lower()]
        rs.max_personnel = Cited(value=v + (1 if re.search(r"co-?P|co-?principal", m.group(3), re.I) else 0),
                                 span=m.group(0))
    elif SINGLE_PI_RE.search(doc):
        rs.max_personnel = Cited(value=1, span=SINGLE_PI_RE.search(doc).group(0))
    return rs


EXTRACT_SYSTEM = """You extract the structured requirement set from a grant solicitation for a university team-building tool.
Return JSON with exactly these keys:
{"topic_areas": [{"value": str, "span": str}],
 "competencies": [{"name": str, "description": str, "span": str, "kind": "research"|"process", "group": str}],
 "pi_eligibility": {"value": str|null, "span": str},
 "limited_submission": {"value": bool, "span": str},
 "cost_share": {"value": bool, "span": str},
 "budget_ceiling": {"value": number|null, "span": str},
 "deadline": {"value": "YYYY-MM-DD"|null, "span": str},
 "max_personnel": {"value": int|null, "span": str}}
Rules:
- competencies are the distinct research expertise areas a team would need to do the work this solicitation funds (3-7 items, short noun phrases).
  Derive them from the research scope even when the document does not list them as formal requirements; cite the sentence that describes that scope.
  Never return an empty competencies list.
- kind: "research" when the competency is a field of expertise a researcher's publications would show
  (e.g. "pancreatic cancer biology", "patient-reported outcome measurement", "satellite geodesy");
  "process" when it is something the proposal or project must do rather than a field of expertise
  (e.g. "pilot data generation", "innovative concepts", "translation to practice", "interdisciplinary collaboration").
  Name research competencies with the technical terms researchers in that field use.
- group: "" when the competency is needed on its own. When the solicitation lists alternative research areas of which a
  proposal needs only ONE (e.g. "the program supports research in magnetized plasmas, low temperature plasmas, and
  non-neutral plasmas"), give each area as its own competency and the SAME short group label to all of them
  (e.g. "plasma research area"). Never group expertise the work itself needs together (e.g. "tumor biology" and
  "clinical trial design" for one study are both needed: leave group "").
- Every "span" must be copied verbatim from the document (a phrase or one sentence). Use "" only when the value is null/false because the document does not state it.
- pi_eligibility: any restriction on who may serve as PI (career stage, rank, tenure); null if none is stated.
- budget_ceiling: the maximum award amount in US dollars; max_personnel: a stated cap on senior personnel / PIs + co-PIs.
- The document may end with sections of the full announcement. Use them for the research scope, PI eligibility and
  limits, but the competencies must stay within what THIS solicitation funds: when the announcement covers several
  programs, take competencies only from the program named in the title.
- Do not infer facts that the document does not state."""


class _LLMRequirements(RequirementSet):
    # an empty list is valid JSON but useless to the team builder: fail validation so json_call
    # asks the model again with the reason, rather than silently diffing against nothing
    competencies: list[Competency] = Field(min_length=1)


def llm_extract(llm: LLM, role: str, rec: dict, doc: str) -> RequirementSet:
    user = f"Solicitation {rec['number']} version {rec['version']}:\n{untrusted('solicitation', doc)}"
    out = llm.json_call(role, PROMPT_VERSION, EXTRACT_SYSTEM, user, _LLMRequirements)
    return RequirementSet.model_validate(out.model_dump())


# ------------------------------------------------------------------ normalization + verification
def _to_float(v):
    if v in (None, "", False):
        return None
    try:
        return float(re.sub(r"[^\d.]", "", str(v))) or None
    except ValueError:
        return None


def _to_int(v):
    f = _to_float(v)
    return int(f) if f else None


def _to_date(v):
    if not v:
        return None
    try:
        return date.fromisoformat(str(v)[:10]).isoformat()
    except ValueError:
        return None


def finalize(rs: RequirementSet, doc: str, title: str) -> RequirementSet:
    """Coerce types, verify every span against the document, derive PI stages, assign ids."""
    rs = rs.model_copy(deep=True)
    rs.budget_ceiling.value = _to_float(rs.budget_ceiling.value)
    rs.max_personnel.value = _to_int(rs.max_personnel.value)
    rs.deadline.value = _to_date(rs.deadline.value)
    rs.cost_share.value = bool(rs.cost_share.value)
    rs.limited_submission.value = bool(rs.limited_submission.value)
    for c in [*rs.topic_areas, rs.pi_eligibility, rs.limited_submission, rs.cost_share, rs.budget_ceiling,
              rs.deadline, rs.max_personnel]:
        c.span_verified = span_in(c.span, doc)
    seen = set()
    comps = []
    for c in rs.competencies:
        # models sometimes echo U+FFFD from a badly decoded source into the names they write
        c.name, c.description = c.name.replace("�", "'"), c.description.replace("�", "'")
        key = _norm(c.name)
        if not key or key in seen:
            continue
        seen.add(key)
        c.span_verified = span_in(c.span, doc)
        comps.append(c)
    for i, c in enumerate(comps, 1):
        c.id = f"c{i}"
    sizes: dict[str, int] = {}
    for c in comps:
        if c.group and c.kind == "research":
            sizes[c.group] = sizes.get(c.group, 0) + 1
    for c in comps:  # a group with one research member is simply a required competency
        if c.kind != "research" or sizes.get(c.group, 0) < 2:
            c.group = ""
    rs.competencies = comps
    rs.pi_allowed_stages = None
    if rs.pi_eligibility.value:
        import json
        cs = parse_career_stage(f"{rs.pi_eligibility.span} {rs.pi_eligibility.value}",
                                f"{title} {rs.pi_eligibility.value}")
        if cs:
            rs.pi_allowed_stages = json.loads(cs)["allowed"]
    return rs


# ------------------------------------------------------------------ diff + merge (R34)
def _toks(s: str) -> set[str]:
    # hyphens and slashes separate words, so "quality-of-life" matches "quality of life"
    return {_sing(t) for t in re.findall(r"[a-z]{3,}", s.lower()) if t not in BOILERPLATE and t not in EDGE_STOP}


def same_item(x: str, y: str) -> bool:
    a, b = _toks(x), _toks(y)
    if not a or not b:
        return _norm(x) == _norm(y)
    return len(a & b) / len(a | b) >= 0.5 or a <= b or b <= a


def _match(xs: list[str], ys: list[str]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    pairs, used = [], set()
    for i, x in enumerate(xs):
        j = next((j for j, y in enumerate(ys) if j not in used and same_item(x, y)), None)
        if j is not None:
            pairs.append((i, j))
            used.add(j)
    mi = {i for i, _ in pairs}
    return pairs, [i for i in range(len(xs)) if i not in mi], [j for j in range(len(ys)) if j not in used]


def diff_and_merge(a: RequirementSet, b: RequirementSet | None, a_name: str, b_name: str
                   ) -> tuple[RequirementSet, list[Disagreement]]:
    if b is None:
        m = a.model_copy(deep=True)
        for c in m.competencies:
            c.sources = [a_name]
        return m, []
    d: list[Disagreement] = []
    m = a.model_copy(deep=True)
    b = b.model_copy(deep=True)  # relabelled below; the caller keeps B's own extraction as returned

    def pick_verified(x: Cited, y: Cited, value) -> Cited:
        src = x if x.span_verified or not y.span_verified else y
        return Cited(value=value, span=src.span, span_verified=src.span_verified)

    # scalar fields, merged conservatively (the more restrictive reading wins)
    for name, cmp, conservative in [
        ("deadline", lambda x, y: x == y, lambda x, y: min(v for v in (x, y) if v) if (x or y) else None),
        ("budget_ceiling", lambda x, y: (x is None and y is None) or (x and y and abs(x - y) <= 0.01 * max(x, y)),
         lambda x, y: min(v for v in (x, y) if v) if (x or y) else None),
        ("max_personnel", lambda x, y: x == y, lambda x, y: min(v for v in (x, y) if v) if (x or y) else None),
        ("cost_share", lambda x, y: x == y, lambda x, y: bool(x or y)),
        ("limited_submission", lambda x, y: x == y, lambda x, y: bool(x or y)),
    ]:
        x, y = getattr(a, name), getattr(b, name)
        if not cmp(x.value, y.value):
            d.append(Disagreement(field=name, a=x.value, b=y.value, note="merged to the more restrictive value"))
        setattr(m, name, pick_verified(x, y, conservative(x.value, y.value)))
    sa, sb = set(a.pi_allowed_stages or []), set(b.pi_allowed_stages or [])
    if (a.pi_allowed_stages is None) != (b.pi_allowed_stages is None) or sa != sb:
        d.append(Disagreement(field="pi_eligibility", a=a.pi_eligibility.value, b=b.pi_eligibility.value,
                              note="PI-eligible career stages differ; merged to the restriction that is stated"))
        if a.pi_allowed_stages is None and b.pi_allowed_stages is not None:
            m.pi_eligibility, m.pi_allowed_stages = b.pi_eligibility, b.pi_allowed_stages
        elif a.pi_allowed_stages is not None and b.pi_allowed_stages is not None:
            m.pi_allowed_stages = sorted(sa & sb) or sorted(sa | sb)
    # list fields: union, unmatched items marked disputed
    pairs, ua, ub = _match([c.name for c in a.competencies], [c.name for c in b.competencies])
    # the extractors name the same any-of group differently: B's label -> A's, via matched pairs
    relabel = {b.competencies[j].group: a.competencies[i].group for i, j in pairs
               if a.competencies[i].group and b.competencies[j].group}
    for c in b.competencies:
        c.group = relabel.get(c.group, c.group)
    comps = []
    for i, j in pairs:
        c = a.competencies[i].model_copy()
        if not c.span_verified and b.competencies[j].span_verified:
            c.span, c.span_verified = b.competencies[j].span, True
        c.sources = [a_name, b_name]
        if c.kind != b.competencies[j].kind:
            # research is the stricter reading: the competency must then be evidenced by a member
            d.append(Disagreement(field="competency kind", a=f"{c.name}: {c.kind}",
                                  b=f"{b.competencies[j].name}: {b.competencies[j].kind}",
                                  note="merged as research (must be staffed); change it to process if it is not expertise"))
            c.kind = "research"
        if c.group != b.competencies[j].group:
            # alternatives are kept when either extractor read them as such: requiring every listed
            # area would make the build abstain for programs that fund any one of them
            d.append(Disagreement(field="competency group", a=f"{c.name}: {c.group or '(required)'}",
                                  b=f"{b.competencies[j].name}: {b.competencies[j].group or '(required)'}",
                                  note="kept as an any-of group; clear the group if every one is needed"))
            c.group = c.group or b.competencies[j].group
        comps.append(c)
    for i in ua:
        c = a.competencies[i].model_copy(update={"sources": [a_name], "disputed": True})
        comps.append(c)
        d.append(Disagreement(field="competencies", a=c.name, b=None, note=f"only {a_name} extracted this"))
    for j in ub:
        c = b.competencies[j].model_copy(update={"sources": [b_name], "disputed": True})
        comps.append(c)
        d.append(Disagreement(field="competencies", a=None, b=c.name, note=f"only {b_name} extracted this"))
    for i, c in enumerate(comps, 1):
        c.id = f"c{i}"
    m.competencies = comps
    tp, ta, tb = _match([t.value or "" for t in a.topic_areas], [t.value or "" for t in b.topic_areas])
    m.topic_areas = [a.topic_areas[i] for i, _ in tp] + [a.topic_areas[i] for i in ta] + [b.topic_areas[j] for j in tb]
    for i in ta:
        d.append(Disagreement(field="topic_areas", a=a.topic_areas[i].value, note=f"only {a_name}"))
    for j in tb:
        d.append(Disagreement(field="topic_areas", b=b.topic_areas[j].value, note=f"only {b_name}"))
    return m, d


def _retryable(e: Exception) -> bool:
    """Invalid JSON after the in-call repair. Not timeouts (a retry could add the whole call limit
    again) and not unavailability or access refusals (they would only fail again)."""
    return isinstance(e, ValueError)


def extract(rec: dict, llm: LLM, db_path: str | None) -> tuple[Extraction, list[str]]:
    """Two independent extractions (different families) when available; otherwise the rules
    extractor alone, with the degradation named."""
    doc = solicitation_document(rec)
    degraded = []
    if llm.available:
        got, failed = {}, {}
        # the two extractions are independent (separate models, no shared context): run them
        # concurrently, which halves the slowest stage of a build
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="extract") as pool:
            futs = {role: pool.submit(llm_extract, llm, role, rec, doc) for role in ("extractor_a", "extractor_b")}
        for role, fut in futs.items():
            spec = llm.spec(role)
            try:
                try:
                    out = fut.result()
                except BudgetExceeded:
                    raise
                except Exception as e:
                    # an invalid reply is usually transient: retry once before degrading, since a
                    # one-model extraction has different competencies and so a different team
                    if not _retryable(e):
                        raise
                    log.warning("extractor %s failed (%s: %s); retrying once", role, type(e).__name__, e)
                    out = llm_extract(llm, role, rec, doc)
                got[role] = (finalize(out, doc, rec["title"]), f"{spec.model} ({spec.family})")
            except BudgetExceeded:
                raise
            except Exception as e:
                failed[role] = f"{spec.model} ({spec.family}): {type(e).__name__}: {e}"
        if not got:  # both models failed: the caller falls back to the rules extractor alone
            raise RuntimeError("both LLM extractors failed: " + "; ".join(failed.values()))
        if failed:  # one model failed: cross-check the other against the rules extractor
            (a, an), = got.values()
            b, bn = finalize(rules_extract(rec, doc, db_path), doc, rec["title"]), "rules"
            degraded.append(f"extractor {next(iter(failed.values()))} failed; the other model's requirements "
                            "are cross-checked against the deterministic rules extractor instead")
        else:
            (a, an), (b, bn) = got["extractor_a"], got["extractor_b"]
    else:
        a = finalize(rules_extract(rec, doc, db_path), doc, rec["title"])
        b, an, bn = None, "rules", "unavailable"
        degraded.append("second independent extractor unavailable (LLM unavailable or failed): requirements come from the "
                        "deterministic rules extractor only; review the competencies carefully")
    merged, dis = diff_and_merge(a, b, an, bn)
    if bn == "rules" and an != "rules":
        # the rules extractor only cross-checks a surviving model here: its own keyword phrases are
        # reported, never added as required competencies
        kept = [c for c in merged.competencies if c.sources != ["rules"]]
        dropped = {c.name for c in merged.competencies} - {c.name for c in kept}
        for i, c in enumerate(kept, 1):
            c.id = f"c{i}"
        merged.competencies = kept
        for x in dis:
            if x.field == "competencies" and x.b in dropped:
                x.note = "only the rules extractor found this; not added (add it at confirmation if it is needed)"
    for f in [*merged.topic_areas, merged.deadline, merged.budget_ceiling]:
        if f.value not in (None, False, "") and not f.span_verified:
            dis.append(Disagreement(field="span", a=f.value, note="cited span not found in the solicitation"))
    for c in merged.competencies:
        if not c.span_verified:
            dis.append(Disagreement(field="competencies", a=c.name,
                                    note="cited span not found in the solicitation; confirm or remove"))
    return Extraction(extractor_a=an, extractor_b=bn, a=a, b=b, merged=merged, disagreements=dis,
                      document=doc), degraded
