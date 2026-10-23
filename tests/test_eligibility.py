import json
from datetime import date

from vtgrants.eligibility import (faculty_exclusion, opportunity_rules, parse_career_stage,
                                  parse_limited_submission)


def stage(title, text=""):
    r = parse_career_stage(f"{title}. {text}", title)
    return set(json.loads(r)["allowed"]) if r else None


def test_career_program_title():
    assert stage("Faculty Early Career Development Program (CAREER)") == {"early"}


def test_lowercase_career_in_title_is_not_a_restriction():
    assert stage("Career pathways in advanced manufacturing") is None


def test_broader_impacts_mention_is_not_a_restriction():
    assert stage("Mathematical Biology", "Projects should train students and early-career researchers.") is None


def test_k99_postdoc_and_student_only():
    assert stage("NIH Pathway to Independence Award (Parent K99/R00)") == {"postdoc"}
    assert stage("Doctoral Dissertation Research Improvement Grants") == set()


def test_mid_career():
    assert stage("Mid-Career Advancement (MCA)") == {"mid", "senior"}


def test_text_rule_untenured():
    assert stage("Young faculty in chemistry", "") == {"early"}
    assert stage("Some Program", "The PI must be an untenured assistant professor at the time of submission.") == {"early"}


def test_limited_submission_patterns():
    assert parse_limited_submission("Limit on Number of Proposals per Organization: 2")[0]
    assert parse_limited_submission("Only one application per institution is allowed.")[0]
    assert parse_limited_submission("This is a limited submission opportunity.")[0]
    assert parse_limited_submission("Only one NIOSH training grant application per institution, college or university is allowed.")[0]
    assert parse_limited_submission("Special Instructions: Only one application is allowed per institution.")[0]
    assert not parse_limited_submission("Investigators may submit multiple proposals.")[0]


def test_real_nsf_restricted_eligibility_texts():
    for text in ["Proposals may only be submitted by accredited Historically Black Colleges and Universities (HBCUs) that have faculty",
                 "Organizations eligible to submit TCUP proposals are federally recognized Tribal Colleges and Universities",
                 "Eligible institutions are MSIs that offer graduate degrees in NSF STEM areas"]:
        r = opportunity_rules(_opp(eligibility_text=text), TODAY)
        assert r.opp_level_exclusion, text
    ok = opportunity_rules(_opp(eligibility_text="Proposals may only be submitted by institutions of higher education, "
                                                 "including Historically Black Colleges and Universities."), TODAY)
    assert ok.opp_level_exclusion is None


def _opp(**kw):
    base = {"title": "Program", "description": "", "eligibility_text": "", "close_date": "2026-12-01",
            "close_date_text": None, "applicant_types": json.dumps([{"id": "06"}]), "career_stage": None,
            "limited_submission": 0, "limited_submission_note": None}
    base.update(kw)
    return base


TODAY = date(2026, 9, 23)


def test_deadline_passed_excludes_everyone():
    r = opportunity_rules(_opp(close_date="2026-01-01"), TODAY)
    assert "deadline passed" in faculty_exclusion({"career_stage": "senior"}, r)


def test_ineligible_applicant_type():
    r = opportunity_rules(_opp(applicant_types=json.dumps([{"id": "12"}])), TODAY)
    assert r.opp_level_exclusion


def test_hbcu_only_text_excludes():
    r = opportunity_rules(_opp(eligibility_text="Eligibility is limited to Historically Black Colleges and Universities."), TODAY)
    assert r.opp_level_exclusion and "institution type" in r.opp_level_exclusion


def test_career_stage_filter_and_default_postdoc_rule():
    r = opportunity_rules(_opp(career_stage=json.dumps({"allowed": ["early"], "basis": "title"})), TODAY)
    assert faculty_exclusion({"career_stage": "senior", "rank": "Professor"}, r)
    assert faculty_exclusion({"career_stage": "early", "rank": "Assistant Professor"}, r) is None
    r2 = opportunity_rules(_opp(), TODAY)
    assert faculty_exclusion({"career_stage": "postdoc", "rank": "Postdoctoral Associate"}, r2)
    assert faculty_exclusion({"career_stage": "research", "rank": "Research Scientist"}, r2) is None


def test_rolling_deadline_flagged_not_excluded():
    r = opportunity_rules(_opp(close_date=None, close_date_text="Proposals accepted anytime"), TODAY)
    assert r.opp_level_exclusion is None and any("anytime" in f for f in r.flags)
