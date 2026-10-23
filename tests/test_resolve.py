import json

from vtgrants.db import connect, set_state, upsert
from vtgrants.resolve import decide, dept_compat, resolve_awards


def _fac(fid, name, last, given, dept, hire="2010-08-10"):
    return {"faculty_id": fid, "display_name": name, "last_name": last, "given_names": given, "department": dept,
            "hire_date": hire, "roster_source": "t", "career_stage": "senior", "rank": "Professor"}


def _db(tmp_path, faculty, awards, people):
    con = connect(tmp_path / "r.sqlite")
    upsert(con, "faculty", faculty, ["faculty_id"])
    upsert(con, "award", awards, ["award_id"])
    for p in people:
        con.execute("INSERT INTO award_person (award_id, role, name_raw, email) VALUES (?,?,?,?)",
                    (p[0], p[1], p[2], p[3] if len(p) > 3 else None))
    con.commit()
    return con


AW = {"source": "nsf", "sub_agency": "MPS/DMS", "title": "Model reduction", "abstract": "model reduction",
      "start_date": "2019-09-01"}


def status(con, name):
    return con.execute("SELECT match_status, faculty_id, match_confidence FROM award_person WHERE name_raw=?", (name,)).fetchone()


def test_unique_full_name_links(tmp_path):
    con = _db(tmp_path, [_fac("F-1", "Gugercin, Serkan", "gugercin", "serkan", "Mathematics")],
              [AW | {"award_id": "nsf:1"}], [("nsf:1", "PI", "Serkan Gugercin", "gugercin@vt.edu")])
    resolve_awards(con)
    assert tuple(status(con, "Serkan Gugercin"))[:2] == ("auto", "F-1")


def test_two_roster_members_same_name_goes_to_review(tmp_path):
    con = _db(tmp_path, [_fac("F-1", "Wang, Wei", "wang", "wei", "Mathematics"),
                         _fac("F-2", "Wang, Wei", "wang", "wei", "Chemistry")],
              [AW | {"award_id": "nsf:1"}], [("nsf:1", "PI", "Wei Wang")])
    resolve_awards(con)
    s = status(con, "Wei Wang")
    assert s[0] == "review" and s[1] is None  # never silently merged
    assert con.execute("SELECT COUNT(*) FROM review_queue WHERE status='open'").fetchone()[0] == 2


def test_award_long_before_hire_is_penalised(tmp_path):
    con = _db(tmp_path, [_fac("F-1", "Smith, Jane", "smith", "jane", "Mathematics", hire="2024-08-10")],
              [AW | {"award_id": "nsf:1", "start_date": "2012-01-01", "sub_agency": "ENG/CMMI"}],
              [("nsf:1", "PI", "Jane Smith")])
    resolve_awards(con)
    assert status(con, "Jane Smith")[0] != "auto"


def test_orcid_grant_number_is_decisive(tmp_path):
    con = _db(tmp_path, [_fac("F-1", "Li, Wei", "li", "wei", "Physics"), _fac("F-2", "Li, Wei", "li", "wei", "Chemistry")],
              [AW | {"award_id": "nsf:1923221"}], [("nsf:1923221", "PI", "Wei Li")])
    set_state(con, "orcid", "fundings:F-2", json.dumps([{"grant_numbers": ["CHE-1923221"]}]))
    con.commit()
    resolve_awards(con)
    s = status(con, "Wei Li")
    assert tuple(s) == ("auto", "F-2", 1.0)  # the same-name rival is demoted, not merged


def test_human_decision_survives_rerun(tmp_path):
    con = _db(tmp_path, [_fac("F-1", "Wang, Wei", "wang", "wei", "Mathematics"),
                         _fac("F-2", "Wang, Wei", "wang", "wei", "Chemistry")],
              [AW | {"award_id": "nsf:1"}], [("nsf:1", "PI", "Wei Wang")])
    resolve_awards(con)
    decide(con, "nsf:1|PI|Wei Wang", "F-1")
    resolve_awards(con)
    assert tuple(status(con, "Wei Wang"))[:2] == ("confirmed", "F-1")


def test_dept_compat():
    assert dept_compat({"source": "nsf", "sub_agency": "MPS/DMS"}, "Statistics") == 1
    assert dept_compat({"source": "nsf", "sub_agency": "MPS/CHE"}, "Mathematics") == -1
    assert dept_compat({"source": "nsf", "sub_agency": "ENG/CMMI"}, "Mathematics") == 0
