"""Hard-filter rules parsed from solicitation text, and per-faculty exclusion checks.

Parsing is deliberately conservative: a phrase such as "early-career researchers" in a
broader-impacts paragraph is NOT a restriction. Career-stage restrictions are taken from
the title (program-defining words like CAREER, K99, Postdoctoral Fellowship) or from
text with an explicit eligibility cue ("must be", "eligible", "limited to").
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

VT_APPLICANT_CODES = {"06", "25", "99"}  # public higher-ed / others-see-text / unrestricted

# stage labels mirror collectors.local.career_stage
PI_ELIGIBLE_DEFAULT = {"early", "mid", "senior", "research", "instructional", "admin"}
# ASSUMPTION (needs VT Office of Sponsored Programs policy): postdocs are not PI-eligible
# without an exception; instructional/admin faculty are eligible. Change here once confirmed.

TITLE_RULES: list[tuple[re.Pattern, list[str], str]] = [
    (re.compile(r"\bK99\b|Pathway to Independence", re.I), ["postdoc"], "K99/R00 pathway award"),
    (re.compile(r"\b(Dissertation|Predoctoral|Graduate Research Fellowship|Doctoral Fellowship)\b", re.I), [],
     "student-only award"),
    (re.compile(r"Postdoctoral (Research )?Fellowship", re.I), ["postdoc"], "postdoctoral fellowship"),
    (re.compile(r"\bMid[- ]Career\b", re.I), ["mid", "senior"], "mid-career program"),
    (re.compile(r"\bOutstanding Investigator\b|\bSenior Scientist\b", re.I), ["senior"], "senior investigator award"),
    (re.compile(r"\bMentored\b.*\bCareer Development\b|\bK0[18]\b|\bK2[35]\b|\bK01\b", re.I),
     ["early", "postdoc", "research"], "mentored career development (K) award"),
    # case-sensitive on purpose: NSF's program is written 'CAREER'; lowercase 'career' is ordinary prose
    (re.compile(r"\bCAREER\b"), ["early"], "NSF CAREER program"),
]
EARLY_TITLE_CI = re.compile(r"Early[- ]Career (Development|Faculty|Investigator|Research|Award)|"
                            r"Faculty Early Career|Young (Investigator|Faculty)|New Investigator", re.I)

TEXT_RULES: list[tuple[re.Pattern, list[str], str]] = [
    (re.compile(r"(must|shall) (be|hold) (an? )?(untenured|pre-tenure|tenure-track assistant|assistant professor)"
                r"|eligib\w+ .{0,80}\b(untenured|pre-tenure)\b|limited to (early[- ]career|untenured)", re.I),
     ["early"], "text requires untenured / early-career PI"),
    (re.compile(r"(must|shall) (be|hold) (a |the )?(tenured|full professor|rank of (full )?professor|associate professor)", re.I),
     ["mid", "senior"], "text requires tenured / senior PI"),
    (re.compile(r"(must|shall) be (a )?postdoctoral|limited to postdoctoral", re.I), ["postdoc"],
     "text requires postdoctoral applicant"),
]

LIMITED_RULES = [
    re.compile(r"limits? on (the )?number of proposals per organization", re.I),
    re.compile(r"limited[- ]submission", re.I),
    re.compile(r"(only|no more than|up to|a maximum of|limit of) (one|two|three|four|five|\d+)\b[^.]{0,60}?"
               r"(application|proposal|pre-?proposal|submission|nomination)s?\b[^.]{0,40}?"
               r"\b(per|from each|from any|from an?) (eligible )?(organization|institution|university|campus)", re.I),
    re.compile(r"(organization|institution)s? (may|can) (submit|nominate) (only|no more than|up to) (one|two|three|\d+)", re.I),
]

_RESTRICTED_TYPES = (r"(Historically Black Colleges|HBCUs?\b|Tribal Colleges|Tribally Controlled|federally recognized Tribal|"
                     r"Minority[- ]Serving Institutions?|MSIs\b|Hispanic[- ]Serving Institutions?|HSIs\b|"
                     r"community colleges?|two-year (colleges|institutions)|Predominantly Undergraduate Institutions)")
INSTITUTION_RESTRICTIONS = [
    (re.compile(r"(limited|restricted|only|open) (to|for) [^.]{0,60}" + _RESTRICTED_TYPES, re.I),
     "restricted to an institution type Virginia Tech is not"),
    (re.compile(r"(may only be submitted by|eligible (institutions|organizations|applicants) (are|include)|"
                r"organizations eligible to submit [^.]{0,40} are)[^.]{0,80}" + _RESTRICTED_TYPES, re.I),
     "restricted to an institution type Virginia Tech is not"),
    (re.compile(r"(limited|restricted) to .{0,40}EPSCoR (jurisdictions|states)", re.I),
     "restricted to EPSCoR jurisdictions (Virginia is not one; verify)"),
]
FLAG_PATTERNS = [
    (re.compile(r"U\.?S\.? citizens?(hip)?|permanent residents?", re.I), "citizenship/residency requirement in text"),
    (re.compile(r"cost[- ]shar(e|ing) (is )?required", re.I), "cost sharing required"),
]


def parse_career_stage(text: str, title: str | None = None) -> str | None:
    title = title if title is not None else text.split(".")[0][:250]
    for pat, stages, why in TITLE_RULES:
        if pat.search(title):
            return json.dumps({"allowed": stages, "basis": f"title: {why}"})
    if EARLY_TITLE_CI.search(title):
        return json.dumps({"allowed": ["early"], "basis": "title: early-career program"})
    for pat, stages, why in TEXT_RULES:
        m = pat.search(text or "")
        if m:
            return json.dumps({"allowed": stages, "basis": f"{why}: \"{m.group(0)[:120]}\""})
    return None


def parse_limited_submission(text: str) -> tuple[bool, str | None]:
    for pat in LIMITED_RULES:
        m = pat.search(text or "")
        if m:
            s = max(0, m.start() - 60)
            return True, re.sub(r"\s+", " ", text[s:m.end() + 80]).strip()
    return False, None


@dataclass
class OppRules:
    opp_level_exclusion: str | None     # applies to everyone (deadline passed, ineligible institution)
    allowed_stages: set[str] | None     # None = no career-stage restriction
    stage_basis: str | None
    flags: list[str]


def opportunity_rules(opp: dict, today: date) -> OppRules:
    flags: list[str] = []
    excl = None
    if opp.get("close_date"):
        if date.fromisoformat(opp["close_date"]) < today:
            excl = f"deadline passed ({opp['close_date']})"
    else:
        flags.append("no close date listed: " + (opp.get("close_date_text") or "rolling / see solicitation"))
    codes = {str(a.get("id")) for a in json.loads(opp.get("applicant_types") or "[]")}
    if codes and not codes & VT_APPLICANT_CODES:
        excl = excl or "applicant types exclude public institutions of higher education"
    elif codes and codes <= {"25"}:
        flags.append("eligibility given only in text ('others'): verify VT is eligible")
    text = " ".join(x for x in (opp.get("title"), opp.get("description"), opp.get("eligibility_text")) if x)
    for pat, why in INSTITUTION_RESTRICTIONS:
        m = pat.search(opp.get("eligibility_text") or "")
        if m and not re.search(r"(including|such as|and other|encourag)", m.group(0), re.I):
            excl = excl or f"{why}: \"{m.group(0)[:100]}\""
    for pat, why in FLAG_PATTERNS:
        if pat.search(text):
            flags.append(why)
    if opp.get("limited_submission"):
        flags.append("LIMITED SUBMISSION: internal VT competition likely required - " +
                     (opp.get("limited_submission_note") or "")[:160])
    title = opp.get("title") or ""
    if re.search(r"\bCAREER\b|Young Investigator|\bYIP\b|Early Career", title):
        flags.append("career-stage program open to any research topic: similarity is a weak signal here; "
                     "review the full eligible list")
    elif re.search(r"Research Programs\b|Core Research|Broad Agency Announcement|\bBAA\b|\(Parent ", title):
        flags.append("umbrella solicitation spanning many programs: ranking reflects its generic description")
    if opp.get("close_date") and date.fromisoformat(opp["close_date"]).year > today.year + 5:
        flags.append(f"close date {opp['close_date']} is a placeholder (continuous submission)")
    stage = json.loads(opp["career_stage"]) if opp.get("career_stage") else None
    return OppRules(excl, set(stage["allowed"]) if stage else None, stage["basis"] if stage else None, flags)


def faculty_exclusion(fac: dict, rules: OppRules) -> str | None:
    if rules.opp_level_exclusion:
        return rules.opp_level_exclusion
    stage = fac.get("career_stage") or "other"
    if rules.allowed_stages is not None:
        if stage not in rules.allowed_stages:
            return f"career stage '{stage}' ({fac.get('rank')}) not allowed; {rules.stage_basis}"
        return None
    if stage not in PI_ELIGIBLE_DEFAULT:
        return f"'{fac.get('rank')}' not PI-eligible by default (assumed VT policy)"
    return None
