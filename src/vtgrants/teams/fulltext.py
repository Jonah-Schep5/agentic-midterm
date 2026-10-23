"""Full announcement text for a solicitation.

grants.gov's fetchOpportunity carries only a synopsis (about 2 KB), which leaves extraction
little to work with. The full announcement is usually one of:
- a "Full Announcement" attachment on grants.gov (every NIH NOFO, and most other agencies' PDFs);
- the agency page the synopsis links to (`fundingDescLinkUrl`; NSF program pages and solicitations).

This module finds it, converts HTML, PDF or Word to text, keeps the sections that describe the
funded work and who may apply (dropping submission instructions, review procedures and award
administration boilerplate), and caches the result per solicitation version in SQLite. Nothing
here is fatal: without a usable announcement the build extracts from the synopsis and says so.
"""
from __future__ import annotations

import html
import io
import ipaddress
import re
import sqlite3
import zipfile
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from ..config import Settings
from ..http import CachedClient
from ..opportunities.grantsgov import FETCH
from .settings import TeamSettings

ATTACHMENT_URL = "https://apply07.grants.gov/grantsws/rest/opportunity/att/download/{id}"
MAX_BYTES = 20_000_000
MAX_PDF_PAGES = 120
MIN_CHARS = 1500   # shorter "announcements" are stubs that point somewhere else
MIN_NOVEL = 500    # an agency page that only repeats the synopsis adds nothing
MAX_TRIES = 4

SCHEMA = """CREATE TABLE IF NOT EXISTS solicitation_fulltext (
    number TEXT NOT NULL, version INTEGER NOT NULL, url TEXT, source TEXT, text TEXT,
    chars_total INTEGER, note TEXT, fetched_at TEXT, PRIMARY KEY (number, version))"""


@dataclass
class FullText:
    text: str = ""     # the selected sections; "" when nothing usable was found
    url: str = ""
    source: str = ""   # e.g. "grants.gov attachment PAR-27-022-Full-Announcement.html" or "agency page"
    note: str = ""     # why nothing was used, or that the text was truncated

    def as_dict(self) -> dict:
        return {"source": self.source, "url": self.url, "chars": len(self.text), "note": self.note}


# ------------------------------------------------------------------ where the announcement is
def candidates(fetch: dict) -> list[tuple[str, str]]:
    """(url, label) pairs to try, best first: full-announcement attachments, other attachments
    named like an announcement, then the agency link."""
    d = fetch.get("data", fetch) if isinstance(fetch.get("data"), dict) else fetch
    syn = d.get("synopsis") or d.get("forecast") or {}
    ranked = []
    for f in d.get("synopsisAttachmentFolders") or []:
        for a in f.get("synopsisAttachments") or []:
            name = a.get("fileName") or ""
            if not a.get("id") or not re.search(r"\.(pdf|html?|docx)$", name, re.I):
                continue
            label = " ".join(str(x or "") for x in (f.get("folderType"), f.get("folderName"), name,
                                                     a.get("fileDescription")))
            if re.search(r"full[ _-]?announcement", label, re.I):
                rank = 0
            elif re.search(r"(^|[^a-z])(nofo|foa|rfa|baa|rfp|announcement|solicitation|program description)",
                           label, re.I):
                rank = 1
            else:
                continue
            ranked.append((rank, ATTACHMENT_URL.format(id=a["id"]), f"grants.gov attachment {name}"))
    link = (syn.get("fundingDescLinkUrl") or "").strip()
    if link.lower().startswith(("http://", "https://")):
        ranked.append((2, link, "agency page"))
    seen, out = set(), []
    for _, url, label in sorted(ranked, key=lambda r: r[0]):
        if url not in seen:
            seen.add(url)
            out.append((url, label))
    return out


def _public_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host or host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return ip.is_global


def download(url: str, user_agent: str, timeout: float = 30) -> tuple[bytes, str, str]:
    """(body, content type, final url). Public http(s) hosts only, at most MAX_BYTES."""
    if not _public_url(url):
        raise ValueError(f"not a public URL: {url}")
    with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": user_agent}) as c:
        with c.stream("GET", url) as r:
            r.raise_for_status()
            if not _public_url(str(r.url)):
                raise ValueError(f"redirected to a non-public URL: {r.url}")
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if len(buf) > MAX_BYTES:
                    raise ValueError(f"larger than {MAX_BYTES // 1_000_000} MB")
            return bytes(buf), r.headers.get("content-type", ""), str(r.url)


# ------------------------------------------------------------------ to text
_SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg", "form", "button", "select"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table",
          "ul", "ol", "dd", "dt", "td", "th", "blockquote", "pre"}
_HEADINGS = {"h1", "h2", "h3", "h4"}


class _Html(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0
        self.main: tuple[int, int | None] | None = None

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self.skip += 1
        if tag == "main" and self.main is None:
            self.main = (len(self.out), None)
        if tag in _BLOCK:
            self.out.append("\n")
        if tag in _HEADINGS and not self.skip:
            self.out.append("## ")

    def handle_endtag(self, tag):
        if tag in _SKIP and self.skip:
            self.skip -= 1
        if tag == "main" and self.main and self.main[1] is None:
            self.main = (self.main[0], len(self.out))
        if tag in _BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _tidy(t: str) -> str:
    t = t.replace("\ufffd", "")
    t = re.sub(r"[ \t\u00a0\u2002\u2003\u2009\u202f]+", " ", t)
    lines = [ln.strip() for ln in t.splitlines()]
    lines = [ln for ln in lines if ln and ln != "##"]
    return "\n".join(lines)


def html_text(raw: str) -> str:
    """Visible text of a page, with h1-h4 headings marked "## ". Keeps only <main> when the page has one."""
    p = _Html()
    p.feed(raw)
    p.close()
    parts = p.out[p.main[0]:p.main[1]] if p.main else p.out
    return _tidy("".join(parts))  # convert_charrefs has already unescaped entities


_TOC = re.compile(r"(\.\s?){4,}\s*\d+\s*$|\bpage \d+ of \d+\b|^page \d+$", re.I)


def readable(text: str) -> bool:
    """False for a text layer of glyph codes ("/0 /1 /2 ..."), from PDFs whose fonts carry no text map."""
    words = text[:20000].split()
    good = sum(1 for w in words if re.fullmatch(r"\(?[A-Za-z][a-z'’-]+[.,;:)]?", w))
    return len(words) >= 50 and good / len(words) >= 0.4


def pdf_text(body: bytes) -> str:
    from pypdf import PdfReader  # optional dependency: a missing install is reported, not fatal
    reader = PdfReader(io.BytesIO(body))
    text = _tidy("\n".join((pg.extract_text() or "") for pg in reader.pages[:MAX_PDF_PAGES]))
    if not readable(text):
        raise ValueError("the PDF has no readable text layer")
    # tables of contents and running page headers are noise the section filter would keep
    return "\n".join(ln for ln in text.splitlines() if not (len(ln) <= 100 and _TOC.search(ln)))


def docx_text(body: bytes) -> str:
    xml = zipfile.ZipFile(io.BytesIO(body)).read("word/document.xml").decode("utf-8", "replace")
    out = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        txt = html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", para)))
        if re.search(r'<w:pStyle w:val="(Heading|Title)', para):
            txt = "## " + txt
        out.append(txt)
    return _tidy("\n".join(out))


def to_text(body: bytes, content_type: str, url: str) -> tuple[str, bool]:
    """(text, headings_marked). Headings are marked for HTML and Word; PDFs have none."""
    ct = content_type.lower()
    if body[:5] == b"%PDF-":
        return pdf_text(body), False
    if body[:2] == b"PK" and ("word" in ct or url.lower().endswith(".docx") or b"word/document.xml" in body[:4000]):
        return docx_text(body), True
    m = re.search(r"charset=([\w-]+)", ct)
    try:
        raw = body.decode(m.group(1) if m else "utf-8", "replace")
    except LookupError:
        raw = body.decode("utf-8", "replace")
    if "html" in ct or re.search(rb"<(html|body|div|p)[\s>]", body[:5000], re.I):
        return html_text(raw), True
    return _tidy(raw), False


# ------------------------------------------------------------------ which sections to keep
_HEAD = r"^(?:#+ )?(?:(?:section|part)\s+)?\(?(?:[ivx]+|\d+(?:\.\d+)*|[a-h])?[.):]?\s*"
KEEP = re.compile(_HEAD + r"(synopsis( of (the )?program)?|summary of program requirements|"
                  r"(notice of )?funding opportunity (description|purpose)|program description|program overview|"
                  r"introduction|purpose|background|research objectives|program objectives|objectives|"
                  r"scope|eligibility information|eligibility|additional information on eligibility|"
                  r"number of applications|limit on number of proposals)\b", re.I)
DROP = re.compile(_HEAD + r"(application and submission information|proposal preparation|application review|"
                  r"proposal review|review (and selection )?(process|information|criteria)|merit review|"
                  r"nsf proposal processing and review|award administration|agency contacts|program contacts|"
                  r"related programs|program events|additional program resources|other information|reporting|"
                  r"privacy act|about the national science foundation|share)\b", re.I)


def select_sections(text: str, headings_marked: bool) -> str:
    """The scope and eligibility sections. Unmarked headings (PDF text) are recognised only on
    short lines; a page whose heading tags name no scope section is retried that way too. When no
    scope heading is found at all, everything outside dropped sections is kept."""
    lines = text.splitlines()
    if headings_marked and not any(ln.startswith("#") and KEEP.match(ln) for ln in lines):
        return select_sections("\n".join(ln.lstrip("# ") for ln in lines), False)

    def heading(ln: str) -> bool:
        return ln.startswith("#") if headings_marked else len(ln) <= 100

    has_keep = any(heading(ln) and KEEP.match(ln) for ln in lines)
    keeping, out = not has_keep, []
    for ln in lines:
        if heading(ln):
            if KEEP.match(ln):
                keeping = True
            elif DROP.match(ln):
                keeping = False
        if keeping:
            out.append(ln.lstrip("# ").strip() if ln.startswith("#") else ln)
    dedup = [ln for i, ln in enumerate(out) if ln and (i == 0 or ln != out[i - 1])]
    return "\n".join(dedup)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\u2018\u2019]", "'", s)).strip().lower()


def novel_chars(text: str, synopsis: str) -> int:
    """Characters in lines of `text` that the synopsis does not already contain."""
    syn = _norm(synopsis or "")
    return sum(len(ln) for ln in text.splitlines() if len(ln) > 40 and _norm(ln) not in syn)


def cap(text: str, max_chars: int) -> tuple[str, str]:
    if len(text) <= max_chars:
        return text, ""
    cut = text.rfind("\n", 0, max_chars)
    cut = cut if cut > max_chars // 2 else max_chars
    return text[:cut], f"truncated to {cut:,} of {len(text):,} characters"


# ------------------------------------------------------------------ cache + entry point
def cached(con: sqlite3.Connection, number: str, version: int) -> FullText | None:
    con.execute(SCHEMA)
    r = con.execute("SELECT url, source, text, note FROM solicitation_fulltext WHERE number=? AND version=?",
                    (number, int(version))).fetchone()
    return FullText(text=r[2] or "", url=r[0] or "", source=r[1] or "", note=r[3] or "") if r else None


def _store(con: sqlite3.Connection, number: str, version: int, ft: FullText, total: int) -> None:
    con.execute("INSERT OR REPLACE INTO solicitation_fulltext VALUES (?,?,?,?,?,?,?,?)",
                (number, int(version), ft.url, ft.source, ft.text, total, ft.note,
                 datetime.now().isoformat(timespec="seconds")))
    con.commit()


def full_text(con: sqlite3.Connection, s: Settings, ts: TeamSettings, rec: dict, refresh: bool = False,
              fetch: dict | None = None) -> FullText:
    """The full announcement's scope and eligibility sections for this solicitation version.
    Results (including "nothing usable") are cached; transient failures are not, so a later
    build tries again."""
    number, version = rec["number"], int(rec["version"])
    if not refresh and (hit := cached(con, number, version)) is not None:
        return hit
    if not ts.full_text:
        return FullText(note="full-text fetch disabled (VTGRANTS_FULL_TEXT=0)")
    if fetch is None:
        if s.offline:
            return FullText(note="offline: the full announcement was not fetched")
        http = CachedClient(s)
        try:
            fetch = http.post_json(FETCH, {"opportunityId": int(rec["opportunity_id"])})
        except Exception as e:
            return FullText(note=f"grants.gov record unavailable ({type(e).__name__}: {e})")
        finally:
            http.close()
    cands = candidates(fetch)
    notes, transient = [], False
    for url, label in cands[:MAX_TRIES]:
        try:
            body, ctype, final = download(url, s.user_agent)
            text, marked = to_text(body, ctype, final)
        except ImportError as e:
            notes.append(f"{label}: cannot read it ({e})")
            continue
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            transient = transient or not (isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (403, 404, 410))
            notes.append(f"{label}: {type(e).__name__}")
            continue
        except Exception as e:
            notes.append(f"{label}: {type(e).__name__}: {e}")
            continue
        sel = select_sections(text, marked)
        if len(sel) < MIN_CHARS:
            notes.append(f"{label}: only {len(sel)} characters of text")
            continue
        if novel_chars(sel, rec.get("description") or "") < MIN_NOVEL:
            notes.append(f"{label}: repeats the grants.gov synopsis")
            continue
        body_text, note = cap(sel, ts.full_text_max_chars)
        ft = FullText(text=body_text, url=final, source=label, note=note)
        _store(con, number, version, ft, len(text))
        return ft
    ft = FullText(note="; ".join(notes) if notes else "grants.gov links no full announcement")
    if not transient:
        _store(con, number, version, ft, 0)
    return ft
