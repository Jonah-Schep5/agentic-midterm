"""Full announcement text (PROGRESS #8): grants.gov carries only a synopsis, so extraction also
reads the scope and eligibility sections of the full announcement. All offline: downloads are
replaced by canned documents."""
import io
import zipfile

from .teams_support import llm_settings, scripted

from vtgrants.teams import fulltext
from vtgrants.teams.extract import solicitation_document
from vtgrants.teams.fulltext import (FullText, candidates, cap, novel_chars, readable, select_sections,
                                     to_text)
from vtgrants.teams.pipeline import Orchestrator

NOFO = """<html><body><nav>Home | Funding</nav><main>
<h2>Part 1. Overview Information</h2><p>Key dates and participating organizations.</p>
<p>Section I. Notice of Funding Opportunity Description</p>
<h2>Section I. Notice of Funding Opportunity Description</h2>
<p>This NOFO invites applications on tidal energy conversion &amp; marine hydrokinetics. Projects must couple
field measurements of turbulent inflow with numerical models of rotor loading.</p>
<h3>Research Objectives</h3><p>Characterize biofouling of submerged turbine blades and its effect on efficiency.</p>
<h2>Section II. Award Information</h2><p>Up to three awards of $750,000 each.</p>
<h2>Section III. Eligibility Information</h2><p>A PD/PI may be named on only one application.</p>
<h2>Section IV. Application and Submission Information</h2><p>Use form SF424 and the page limits below.</p>
<h2>Section V. Application Review Information</h2><p>Reviewers will score significance.</p>
</main><footer>Contact us</footer></body></html>"""

FETCH = {"data": {"synopsis": {"fundingDescLinkUrl": "https://agency.example.gov/nofo.html"},
                  "synopsisAttachmentFolders": [
                      {"folderType": "Other Supporting Documents", "synopsisAttachments": [
                          {"id": 7, "fileName": "budget-template.xlsx"},
                          {"id": 8, "fileName": "FAQ.pdf", "fileDescription": "Questions and answers"}]},
                      {"folderType": "Full Announcement", "folderName": "Full Announcement", "synopsisAttachments": [
                          {"id": 9, "fileName": "RFA-XX-27-001-Full-Announcement.html"}]}]}}


def test_candidates_put_the_full_announcement_first_then_the_agency_link():
    got = candidates(FETCH)
    assert got[0] == (fulltext.ATTACHMENT_URL.format(id=9), "grants.gov attachment RFA-XX-27-001-Full-Announcement.html")
    assert got[-1] == ("https://agency.example.gov/nofo.html", "agency page")
    assert len(got) == 2                                    # spreadsheets and FAQs are not announcements


def test_sections_keep_scope_and_eligibility_and_drop_instructions():
    text, marked = to_text(NOFO.encode(), "text/html; charset=utf-8", "x.html")
    assert marked and "Home | Funding" not in text and "Contact us" not in text   # only <main>
    sel = select_sections(text, marked)
    assert "tidal energy conversion & marine hydrokinetics" in sel                 # entities decoded
    assert "biofouling" in sel and "three awards" in sel and "only one application" in sel
    assert "SF424" not in sel and "score significance" not in sel and "Key dates" not in sel


def test_unmarked_pdf_style_headings_are_recognised():
    text = "\n".join(["Table of contents", "I. Program Description", "Fund research on coral reef acoustics.",
                      "II. Proposal Preparation Instructions", "Use 11-point font.",
                      "III. Eligibility Information", "Only tenure-track faculty may serve as PI."])
    sel = select_sections(text, False)
    assert "coral reef acoustics" in sel and "tenure-track" in sel and "11-point" not in sel


def test_glyph_code_pdf_text_is_rejected():
    assert not readable(" ".join(f"/{i % 40}" for i in range(400)))
    assert readable("The program supports research in plasma physics and related areas. " * 20)


def test_word_documents_keep_their_headings():
    xml = ('<w:document><w:body><w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Program Description</w:t>'
           '</w:r></w:p><w:p><w:r><w:t>Study glacier calving with seismic arrays.</w:t></w:r></w:p></w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    text, marked = to_text(buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           "nofo.docx")
    assert marked and "## Program Description" in text and "glacier calving" in text


def test_cap_cuts_on_a_line_and_says_so():
    text = "\n".join("line %03d of the announcement text" % i for i in range(200))
    out, note = cap(text, 1000)
    assert len(out) <= 1000 and out.endswith("text") and "truncated" in note
    assert cap("short", 1000) == ("short", "")


def test_novelty_ignores_a_page_that_repeats_the_synopsis():
    syn = "The program supports research in all areas of mathematical sciences with relevance to biology."
    assert novel_chars(syn + "\nShare on Facebook", syn) == 0


def _record(number="RFA-XX-27-001"):
    return {"number": number, "version": 1, "opportunity_id": 1, "title": "Tidal energy",
            "description": "Short synopsis about tidal energy."}


def test_full_text_downloads_selects_and_caches(team_world, monkeypatch):
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    calls = []

    def fake_download(url, ua, timeout=30):
        calls.append(url)
        if url.endswith("/9"):
            return b"<html><body><p>See the agency page.</p></body></html>", "text/html", url   # a stub
        return NOFO.replace("Characterize", "Characterize " + "deeply " * 300).encode(), "text/html", url

    monkeypatch.setattr(fulltext, "download", fake_download)
    ft = fulltext.full_text(o.con(), s, o.ts, _record(), fetch=FETCH)
    assert ft.source == "agency page" and "biofouling" in ft.text and len(calls) == 2
    again = fulltext.full_text(o.con(), s, o.ts, _record(), fetch=FETCH)   # cached: no download
    assert again == ft and len(calls) == 2


def test_transient_failures_are_not_cached(team_world, monkeypatch):
    import httpx
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)

    def down(url, ua, timeout=30):
        raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(fulltext, "download", down)
    ft = fulltext.full_text(o.con(), s, o.ts, _record("RFA-XX-27-002"), fetch=FETCH)
    assert ft.text == "" and "ConnectError" in ft.note
    assert fulltext.cached(o.con(), "RFA-XX-27-002", 1) is None             # a later build tries again


def test_offline_builds_extract_from_the_synopsis_and_say_so(team_world):
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    bid = o.start_build("PD-16-1271", fresh_extraction=True)
    o.run_extraction(bid)
    b = o.get(bid)
    ev = [e for e in b["progress"] if e["stage"] == "full text"]
    if fulltext.cached(o.con(), "PD-16-1271", b["opp_version"]) is None:  # another test may have cached one
        assert ev and ev[0]["status"] == "skipped" and "synopsis only" in ev[0]["detail"]
        assert b["run_log"]["full_text"]["chars"] == 0


def test_cached_full_text_reaches_the_document_and_changes_the_extraction_key(team_world):
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    rec = store.get("PD-16-1271")
    before = o.start_build("PD-16-1271", fresh_extraction=True)
    o.run_extraction(before)
    con = o.con()
    fulltext._store(con, rec["number"], rec["version"],
                    FullText(text="Projects must study zebrafish fin regeneration.", url="https://x.example.gov/a",
                             source="agency page"), 100)
    try:
        bid = o.start_build("PD-16-1271")                   # new document: the old extraction is not reused
        ex = o.run_extraction(bid)
        b = o.get(bid)
        assert "zebrafish fin regeneration" in ex.document and "Full announcement (agency page)" in ex.document
        assert "extraction_reused_from" not in b["run_log"]
        assert b["run_log"]["extraction_key"] != o.get(before)["run_log"]["extraction_key"]
        assert b["run_log"]["full_text"]["source"] == "agency page"
        assert solicitation_document({**rec, "full_text": ""}) == o.get(before)["extraction"]["document"]
    finally:  # the world fixture is shared across modules
        con.execute("DELETE FROM solicitation_fulltext WHERE number='PD-16-1271'")
        con.commit()
