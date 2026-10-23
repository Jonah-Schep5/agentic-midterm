"""Post-build chat (R14). Answers come from the stored run record, not conversational memory,
so "why this person?" is looked up rather than reconstructed. A request that changes team
membership is never answered conversationally: it is parsed into (add, remove) and sent back
through the selection path with the retained members pinned. The chat model also sees the
candidate pool and the last few turns, so "why not X?" and "remove her" resolve against the record."""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from .justify import NUM_RE
from .llm import LLM, untrusted

CHAT_VERSION = "chat-v4"
HISTORY_TURNS = 6
EXCLUSION_EXAMPLES = 5

# re.S: a pasted list of names spans several lines
REPLACE_RE = re.compile(r"\b(?:replace|swap)\s+(?P<a>.+?)\s+(?:with|for)\s+(?P<b>.+)", re.I | re.S)
REMOVE_RE = re.compile(r"\b(?:remove|drop|exclude|take out|kick out|leave out|leave off|get rid of|swap out|replace|"
                       r"without)\s+(?P<a>.+?)(?:\s+from the team)?[.?!]*$", re.I | re.S)
NOT_ON_RE = re.compile(r"(?P<a>.+?)\s+(?:should not|shouldn't|must not|cannot|can't)\s+be\s+on\s+the\s+team", re.I | re.S)
ADD_RE = re.compile(r"\b(?:add|include|put)\s+(?P<b>.+?)(?:\s+(?:to|on|onto) the team)?[.?!]*$", re.I | re.S)
WANT_ON_RE = re.compile(r"\b(?:want|need|like)\s+(?P<b>.+?)\s+(?:on|in|to join)\s+the\s+team", re.I | re.S)
NUM = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten"
ADD_COUNT_RE = re.compile(rf"\b(?:add|include)\s+(?:(?:an)?other\s+|the\s+)?(?P<n>{NUM})\b", re.I)
TEAM_SIZE_RE = re.compile(rf"\bteam\s+of\s+(?:at\s+least\s+)?(?P<n>{NUM})\b|\b(?:at\s+least\s+)?(?P<m>{NUM})\s+"
                          r"(?:people|members|person team|member team)\b", re.I)
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
NEW_TEAM_RE = re.compile(r"\b(?:new|different|another|alternative|fresh)\s+(?:team|set of people|group|people|members)\b|"
                         r"\bcompletely different\b", re.I)
KEEP_RE = re.compile(r"\b(?:keep(?:ing)?|except(?: for)?|but not)\s+(?P<k>.+)", re.I)
QUESTION_RE = re.compile(r"\b(?:why|what|how come|should i|should we)\b", re.I)  # asks about a change, not for one
PRONOUN_RE = re.compile(r"\b(?:him|her|them|this person|that person)\b", re.I)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z ]", " ", s.lower())


def resolve_people(text: str, faculty: dict[str, str]) -> list[str]:
    """Faculty ids named in text, by id or by last name (+ first name when ambiguous)."""
    ids = re.findall(r"F-[0-9a-f]{10}", text)
    t = f" {_norm(text)} "
    for fid, name in faculty.items():
        last, _, first = name.partition(",")
        if f" {_norm(last).strip()} " in t:
            same = [g for g, n in faculty.items() if _norm(n.partition(',')[0]).strip() == _norm(last).strip()]
            if len(same) == 1 or (first.strip() and f" {_norm(first).split()[0]} " in t):
                ids.append(fid)
    return sorted(set(ids))


def _num(s: str) -> int:
    return int(s) if s.isdigit() else WORDS[s.lower()]


def _ranked_outsiders(build: dict | None, team: set[str]) -> list[str]:
    """Pool candidates off the team with verified evidence, strongest first (the "who else" order)."""
    oi = ((build or {}).get("run_log") or {}).get("optimizer_input", {})
    cover = oi.get("cover", {})
    return sorted((f for f in oi.get("pool", []) if f not in team and cover.get(f)),
                  key=lambda f: (-len(cover[f]), -_value(oi, f), f))


def _first_names(text: str, faculty: dict[str, str], build: dict | None) -> list[str]:
    """"Add Andreas": a first name alone, when exactly one candidate in this build's pool has it."""
    pool = ((build or {}).get("run_log") or {}).get("retrieval", {}).get("pool", [])
    t = f" {_norm(text)} "
    hits: dict[str, list[str]] = {}
    for fid in pool:
        first = _norm(faculty.get(fid, "").partition(",")[2]).split()
        if first and len(first[0]) > 2:
            hits.setdefault(first[0], []).append(fid)
    return sorted(ids[0] for name, ids in hits.items() if len(ids) == 1 and f" {name} " in t)


def _count_add(msg: str, build: dict | None, team: set[str]) -> dict | None:
    """"Add 3 of the next best faculty" / "make it a team of at least 4": the strongest outsiders,
    with a note when the pool has fewer candidates with verified evidence than were asked for."""
    m, s = ADD_COUNT_RE.search(msg), TEAM_SIZE_RE.search(msg)
    if not (m or s):
        return None
    n = max(_num(m.group("n")) if m else 0, _num(s.group("n") or s.group("m")) - len(team) if s else 0)
    picked = _ranked_outsiders(build, team)[:n] if n > 0 else []
    if not picked:
        return None
    rev = {"remove": [], "add": picked}
    if len(picked) < n:
        rev["note"] = (f"You asked for {n}, but only {len(picked)} other pool candidate"
                       f"{'s have' if len(picked) != 1 else ' has'} verified evidence for a required competency.")
    return rev


def _last_person(history: list[dict] | None, faculty: dict[str, str]) -> list[str]:
    """The person the most recent turn naming exactly one person was about, for "remove her"."""
    for turn in reversed(history or []):
        ids = resolve_people(turn.get("content") or "", faculty)
        if len(ids) == 1:
            return ids
    return []


def resolve_refs(text: str, faculty: dict[str, str], build: dict | None = None,
                 history: list[dict] | None = None, roles: bool = True) -> list[str]:
    """resolve_people, plus (with roles) "the leader" / "the PI" / "the co-PI" and, when nobody is named,
    pronouns."""
    ids = set(resolve_people(text, faculty))
    res = ((build or {}).get("result") or {}) if roles else {}
    leader = (res.get("leader") or {}).get("leader")
    if leader and re.search(r"\b(?:leader|lead pi|the pi)\b", text, re.I):
        ids.add(leader)
    for role, pat in (("co-PI", r"\bco-?pi\b"), ("senior personnel", r"\bsenior personnel\b")):
        holders = [m["faculty_id"] for m in res.get("team", []) if m.get("role") == role]
        if len(holders) == 1 and re.search(pat, text, re.I):
            ids.add(holders[0])
    if not ids and PRONOUN_RE.search(text):
        ids.update(_last_person(history, faculty))
    return sorted(ids)


def parse_revision(msg: str, faculty: dict[str, str], team: set[str], build: dict | None = None,
                   history: list[dict] | None = None) -> dict | None:
    """(add, remove) for a membership request, None when the message is not one. A request whose
    people cannot be resolved comes back with both lists empty, so the caller can ask who was meant."""
    if QUESTION_RE.search(msg):
        return None
    refs = lambda t: resolve_refs(t, faculty, build, history)
    if NEW_TEAM_RE.search(msg):  # every current member out, except any the user asks to keep
        k = KEEP_RE.search(msg)
        keep = set(refs(k.group("k"))) & team if k else set()
        return {"remove": sorted(team - keep), "add": [], "new_team": True}
    m = REPLACE_RE.search(msg)
    if m:
        return {"remove": refs(m.group("a")), "add": resolve_people(m.group("b"), faculty)}
    m = REMOVE_RE.search(msg) or NOT_ON_RE.search(msg)
    if m:
        return {"remove": [f for f in refs(m.group("a")) if f in team], "add": []}
    m = ADD_RE.search(msg) or WANT_ON_RE.search(msg)
    if m:
        named = resolve_people(m.group("b"), faculty) or _first_names(m.group("b"), faculty, build)
        if not [f for f in named if f not in team]:
            grown = _count_add(msg, build, team)
            if grown:
                return grown
        return {"remove": [], "add": [f for f in named if f not in team]}
    if re.search(r"\b(?:make|want|need|expand|grow|bigger|larger|should be)\b", msg, re.I):
        return _count_add(msg, build, team)
    return None


def _team_line(res: dict) -> str:
    return "; ".join(f"{m['name']} ({m['role']})" for m in res.get("team", []))


def _value(oi: dict, f: str) -> int:
    """The optimizer's second objective per member: metric score plus evidence bonus (0 in older builds)."""
    return (oi.get("scores") or {}).get(f, 0) + (oi.get("evidence") or {}).get(f, 0)


def _value_text(oi: dict, f: str) -> str:
    sc, ev = (oi.get("scores") or {}).get(f), (oi.get("evidence") or {}).get(f)
    return f"score {sc}" if ev is None else f"score {sc} + evidence {ev} = {sc + ev}"


def lost_reason(build: dict, fid: str, comps: dict[str, str]) -> str:
    """Why a pool candidate is not on the team, from the optimizer's own inputs and result."""
    rl = build.get("run_log") or {}
    oi = rl.get("optimizer_input", {})
    cov = oi.get("cover", {}).get(fid, [])
    if not cov:
        return "no verified evidence for any required competency"
    opt = (rl.get("optimizer") or [{}])[-1]
    scores, team = oi.get("scores") or {}, (build.get("result") or {}).get("team", [])
    members = ", ".join(f"{m['name']}: {_value_text(oi, m['faculty_id'])}" for m in team if m["faculty_id"] in scores)
    if members and "score" in opt:
        members += f"; total {opt['score']}"
    return (f"verified evidence for {', '.join(comps.get(c, c) for c in cov)}"
            + (f" ({_value_text(oi, fid)})" if fid in scores else "")
            + f"; the selected team of {opt.get('size', len(team))}" + (f" ({members})" if members else "")
            + " already covers every competency, and the optimizer takes the fewest members, then the highest total "
              "of metric score plus evidence (rubric level of each covered competency), so any team including this "
              "person is larger or totals no higher (ties go to the lower id)")


def deterministic_answer(build: dict, q: str, faculty: dict[str, str], history: list[dict] | None = None) -> str:
    res = build.get("result") or {}
    if res.get("abstained"):
        return "This build did not return a team. " + " ".join(res.get("reasons", []))
    team = {m["faculty_id"]: m for m in res.get("team", [])}
    comps = {c["id"]: c["name"] for c in res.get("competencies", [])}
    ql = q.lower()
    people = resolve_refs(q, faculty, build, history, roles=False)  # "why this leader?" is about the rule
    out = []
    for fid in people:
        if fid in team:
            m = team[fid]
            mt = m["metrics"]
            lines = [f"{m['name']} ({m['department']}) is on the team as {m['role']}, covering: "
                     + ", ".join(comps.get(c, c) for c in m["competencies"]) + "."]
            for c in res.get("claims", []):
                if c["member"] == fid:
                    lines.append(f"- {c['text']} Evidence: \"{c['span'][:200]}\" [{c['record_id']}: {c['record_title']}]")
            lines.append(f"Metrics (database, refreshed {mt.get('metrics_refreshed_at')}): h5 {mt.get('h5_index')}, "
                         f"prior PI awards {mt.get('pi_awards')}, active awards {mt.get('active_awards')}.")
            if res.get("leader", {}).get("leader") == fid:
                lines.append(f"Chosen as leader ({res['leader']['decided_by']}): {res['leader']['reason']}.")
            out.append("\n".join(lines))
        else:
            rl = (build.get("run_log") or {}).get("retrieval", {})
            name = faculty.get(fid, fid)
            if fid in rl.get("exclusions", {}):
                out.append(f"{name} was not considered: {rl['exclusions'][fid]}.")
            elif fid in rl.get("pool", []):
                out.append(f"{name} was in the candidate pool with {lost_reason(build, fid, comps)}.")
            else:
                out.append(f"{name} was not among the retrieved candidates for this solicitation.")
    if out:
        return "\n\n".join(out)
    if re.search(r"who else|other candidates|alternative|considered|instead|runner", ql):
        oi = (build.get("run_log") or {}).get("optimizer_input", {})
        cover = oi.get("cover", {})
        others = sorted((f for f in oi.get("pool", []) if f not in team and cover.get(f)),
                        key=lambda f: (-len(cover[f]), -_value(oi, f), f))
        if others:
            lines = [f"- {faculty.get(f, f)}: {', '.join(comps.get(c, c) for c in cover[f])} ({_value_text(oi, f)})"
                     for f in others[:8]]
            return (f"{len(others)} other pool candidates had verified evidence; the strongest by coverage:\n"
                    + "\n".join(lines) + f"\nThe team ({_team_line(res)}) won because the optimizer takes the fewest "
                    "members that cover every competency, then the highest total of score plus evidence. Ask \"why not <name>?\" "
                    "for one candidate.")
    if re.search(r"\b(lead|leader|pi)\b", ql):
        ld = res.get("leader", {})
        return f"The leader was chosen by {ld.get('decided_by')}: {ld.get('reason')}."
    if re.search(r"dissent|disagree|risk|concern|uncertain|review", ql):
        ds = res.get("dissent", [])
        return ("Dissent record:\n" + "\n".join(f"- [{d['kind']}] {d['detail']}" for d in ds)) if ds else \
            "The dissent record is empty."
    if re.search(r"cost|time|how long|expens", ql):
        return f"The build took {res.get('elapsed_s')} s and cost ${res.get('cost_usd', 0):.4f} in LLM calls."
    return (f"The team is {_team_line(res)}. It covers every required competency with the fewest members the "
            f"constraints allow. Ask about a member by name, the leader, or the dissent record, or ask to add, "
            f"remove or replace someone.")


class _Answer(BaseModel):
    answer: str
    cited_claims: list[int] = Field(default_factory=list)


CHAT_SYSTEM = """You answer questions about a grant team that has already been built. Use ONLY the run record provided.
The record has the team, the selection rule, and the other candidates in the pool with their verified coverage,
score and evidence, and may be followed by the conversation so far (use it to resolve "that", "her", "the other one").
If the record does not contain the answer, say so. Name competencies by name, not by id. Cite claims by their index.
Do not invent numbers. Refer to people by name; do not guess anyone's pronouns. You cannot change the team
yourself; the user changes it by writing e.g. "Add X", "Add 2 more people", "Remove X", "Replace X with Y" or
"Make a new team".
Return {"answer": str, "cited_claims": [int]}."""


SELECTION_RULE = ("The optimizer takes the fewest members whose verified evidence covers every required competency, "
                  "then the highest total of metric score plus evidence (each covered competency adds its rubric "
                  "level, 2 or 3, times the evidence weight), then the lower faculty id. A pool candidate is off the "
                  "team because every team including them is larger or totals no higher.")


def _pool_record(build: dict, faculty: dict[str, str], comps: dict[str, str]) -> list[dict]:
    res, rl = build.get("result") or {}, (build.get("run_log") or {}).get("retrieval", {})
    team = set(res.get("team_ids") or [])
    oi = (build.get("run_log") or {}).get("optimizer_input", {})
    cover, scores, evid = oi.get("cover", {}), oi.get("scores") or {}, oi.get("evidence") or {}
    out = [{"name": faculty.get(f, f), "verified_coverage": [comps.get(c, c) for c in cover.get(f, [])],
            "score": scores.get(f), "evidence": evid.get(f, 0), "not_selected_because": "selection_rule" if cover.get(f) else
            "no verified evidence for any required competency"} for f in rl.get("pool", []) if f not in team]
    groups: dict[str, list[str]] = {}
    for f, why in sorted(rl.get("exclusions", {}).items()):
        groups.setdefault(why, []).append(faculty.get(f, f))
    # grouped by reason with a few names each: ~90 postdocs share one reason, and "why not X?" for any
    # one of them is answered from the full exclusion list by deterministic_answer
    return out + [{"not_considered_because": why, "count": len(names), "examples": sorted(names)[:EXCLUSION_EXAMPLES]}
                  for why, names in sorted(groups.items(), key=lambda g: -len(g[1]))]


def answer(build: dict, q: str, faculty: dict[str, str], llm: LLM | None, history: list[dict] | None = None) -> dict:
    """history: the earlier turns [{"role", "content"}], oldest first, not including q."""
    res = build.get("result") or {}
    team = set(res.get("team_ids") or [])
    rev = parse_revision(q, faculty, team, build, history)
    if rev and (rev["add"] or rev["remove"]):
        return {"answer": None, "revision": rev}
    if rev is not None and res.get("team"):  # a change was asked for, but of whom is unclear
        return {"answer": f"I couldn't tell who you mean. The team is {_team_line(res)}. Name the person, e.g. "
                          f"\"Remove {res['team'][0]['name'].partition(',')[0]}\", \"Add <last name>\", "
                          f"\"Add 2 more people\" or \"Replace A with B\".",
                "revision": None, "source": "revision parser"}
    base = deterministic_answer(build, q, faculty, history)
    if llm is None or not llm.available or res.get("abstained"):
        return {"answer": base, "revision": None, "source": "run record (deterministic)"}
    named = resolve_refs(q, faculty, build, history, roles=False)
    if named and not set(named) <= team:  # "why not X?": the optimizer's own record answers it exactly
        return {"answer": base, "revision": None, "source": "run record (deterministic)"}
    comps = {c["id"]: c["name"] for c in res.get("competencies", [])}
    rl = build.get("run_log") or {}
    oi, opt = rl.get("optimizer_input", {}), (rl.get("optimizer") or [{}])[-1]
    record = {"team": res["team"], "leader": res["leader"], "competencies": res["competencies"],
              "claims": [{"i": i, **{k: c[k] for k in ("member", "text", "record_id", "record_title")}}
                         for i, c in enumerate(res["claims"], 1)],  # numbered as the UI and export number them
              "dissent": res["dissent"], "selection_rule": SELECTION_RULE,
              "team_values": {m["name"]: {"score": (oi.get("scores") or {}).get(m["faculty_id"]),
                                          "evidence": (oi.get("evidence") or {}).get(m["faculty_id"], 0)}
                              for m in res["team"]} | {"total": opt.get("score")},
              "other_candidates": _pool_record(build, faculty, comps)}
    rec_txt = json.dumps(record, default=str)
    convo = "\n".join(f"{t['role']}: {t['content']}" for t in (history or [])[-HISTORY_TURNS:] if t.get("content"))
    try:
        out = llm.json_call("chat", CHAT_VERSION, CHAT_SYSTEM,
                            "Run record:\n" + untrusted("run-record", rec_txt)
                            + ("\n\nConversation so far:\n" + untrusted("conversation", convo) if convo else "")
                            + f"\n\nQuestion: {q}", _Answer)
    except Exception as e:
        return {"answer": base, "revision": None, "source": f"run record (deterministic; chat model failed: {e})"}
    bad = [n for n in NUM_RE.findall(out.answer) if n not in rec_txt]
    if bad:  # R25: generated numbers must come from the record
        return {"answer": base, "revision": None, "source": f"run record (model answer blocked: numbers {bad})"}
    return {"answer": out.answer, "revision": None, "cited_claims": out.cited_claims, "source": "run record via chat model"}
