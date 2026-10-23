"""SQLite storage. The DDL sticks to types and syntax that also run on Postgres
(TEXT/INTEGER/REAL, ON CONFLICT upserts, no SQLite-only functions in queries);
BLOB maps to BYTEA. See docs/schema.md."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS faculty (
    faculty_id        TEXT PRIMARY KEY,          -- stable internal ID, e.g. F-3f9a2c1b7d
    display_name      TEXT NOT NULL,             -- 'Last, First M.' as in roster
    last_name         TEXT NOT NULL,             -- normalized (lowercase ascii)
    given_names       TEXT NOT NULL,             -- normalized, space separated
    functional_title  TEXT,
    rank              TEXT,
    appointment_type  TEXT,
    tenure            TEXT,
    career_stage      TEXT,                      -- derived: early|mid|senior|postdoc|instructional|research|admin
    department        TEXT,
    college           TEXT,
    hire_date         TEXT,
    scopus_id         TEXT,
    scopus_id_shared  INTEGER DEFAULT 0,         -- 1 when roster assigns the same Scopus ID to >1 person
    orcid             TEXT,
    openalex_id       TEXT,
    openalex_confidence REAL,
    h_index           INTEGER,
    h5_index          INTEGER,                   -- h-index over the last 5 years (roster / Elsevier)
    top_quartile_pct  REAL,                      -- % of output in top-quartile journals (roster / Elsevier)
    scholarly_output  INTEGER,
    citation_count    INTEGER,
    metrics_refreshed_at TEXT,                   -- ISO date publications/metrics were last refreshed
    roster_source     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_faculty_last ON faculty(last_name);
CREATE INDEX IF NOT EXISTS ix_faculty_scopus ON faculty(scopus_id);

CREATE TABLE IF NOT EXISTS faculty_name_variant (
    faculty_id  TEXT NOT NULL REFERENCES faculty(faculty_id),
    variant     TEXT NOT NULL,                   -- raw spelling seen in a source
    source      TEXT NOT NULL,
    PRIMARY KEY (faculty_id, variant, source)
);

CREATE TABLE IF NOT EXISTS publication (
    pub_id          TEXT PRIMARY KEY,            -- 'scopus:<EID>' or 'openalex:W..'
    doi             TEXT,
    title           TEXT NOT NULL,
    year            INTEGER,
    venue           TEXT,
    abstract        TEXT,
    author_keywords TEXT,
    author_keywords_source TEXT,                 -- NULL = Scopus; europepmc|elsevier when backfilled
    index_keywords  TEXT,
    doc_type        TEXT,
    cited_by        INTEGER,
    url             TEXT,
    source          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_pub_doi ON publication(doi);
CREATE INDEX IF NOT EXISTS ix_pub_year ON publication(year);

-- Keyword layer of the graph: keyword nodes and publication -> keyword edges. `source` names
-- who assigned the keyword (see keywords.py): author:* keywords were chosen by the paper's
-- authors and are part of its text; index:*, mesh:* and openalex:* were assigned by an indexer
-- or a classifier and are used to find and connect papers, never as quoted evidence.
CREATE TABLE IF NOT EXISTS keyword (
    kw_id    TEXT PRIMARY KEY,                   -- normalized phrase: lowercase, singular, single-spaced
    display  TEXT NOT NULL                       -- first surface form seen
);
CREATE TABLE IF NOT EXISTS publication_keyword (
    pub_id   TEXT NOT NULL REFERENCES publication(pub_id),
    kw_id    TEXT NOT NULL REFERENCES keyword(kw_id),
    source   TEXT NOT NULL,                      -- author:scopus|author:europepmc|author:elsevier|index:scopus|mesh:europepmc|openalex:keyword|openalex:topic
    score    REAL,                               -- classifier confidence (OpenAlex); NULL otherwise
    PRIMARY KEY (pub_id, kw_id, source)
);
CREATE INDEX IF NOT EXISTS ix_pubkw_kw ON publication_keyword(kw_id);
-- One row per publication looked up at a keyword source, found or not, so backfills resume
-- without asking again about papers a source does not hold.
CREATE TABLE IF NOT EXISTS keyword_lookup (
    pub_id       TEXT NOT NULL,
    source       TEXT NOT NULL,                  -- europepmc|elsevier|openalex
    found        INTEGER NOT NULL,
    looked_up_at TEXT NOT NULL,
    PRIMARY KEY (pub_id, source)
);

CREATE TABLE IF NOT EXISTS authorship (
    pub_id          TEXT NOT NULL REFERENCES publication(pub_id),
    position        INTEGER NOT NULL,
    author_name     TEXT NOT NULL,
    author_ext_id   TEXT,                        -- Scopus author ID / OpenAlex author ID
    faculty_id      TEXT REFERENCES faculty(faculty_id),
    PRIMARY KEY (pub_id, position)
);
CREATE INDEX IF NOT EXISTS ix_auth_fac ON authorship(faculty_id);
CREATE INDEX IF NOT EXISTS ix_auth_ext ON authorship(author_ext_id);

CREATE TABLE IF NOT EXISTS award (
    award_id     TEXT PRIMARY KEY,               -- '<source>:<native id>'
    source       TEXT NOT NULL,                  -- nsf|nih|usaspending|orcid
    agency       TEXT,
    sub_agency   TEXT,
    program      TEXT,
    title        TEXT,
    abstract     TEXT,
    start_date   TEXT,
    end_date     TEXT,
    amount       REAL,
    url          TEXT,
    raw_json     TEXT
);
CREATE INDEX IF NOT EXISTS ix_award_program ON award(program);

CREATE TABLE IF NOT EXISTS award_person (
    award_id       TEXT NOT NULL REFERENCES award(award_id),
    role           TEXT NOT NULL,                -- PI|coPI
    name_raw       TEXT NOT NULL,
    email          TEXT,
    faculty_id     TEXT REFERENCES faculty(faculty_id),
    match_confidence REAL,
    match_status   TEXT NOT NULL DEFAULT 'pending', -- pending|auto|review|rejected|no_candidate|confirmed
    match_basis    TEXT,
    PRIMARY KEY (award_id, role, name_raw)
);
CREATE INDEX IF NOT EXISTS ix_ap_fac ON award_person(faculty_id);

CREATE TABLE IF NOT EXISTS review_queue (
    item_type       TEXT NOT NULL,               -- award_person|openalex_author
    item_key        TEXT NOT NULL,               -- e.g. 'nsf:123|PI|Jane Doe'
    person_name     TEXT NOT NULL,
    candidate_faculty_id TEXT NOT NULL,
    confidence      REAL NOT NULL,
    reasons         TEXT NOT NULL,               -- JSON list
    status          TEXT NOT NULL DEFAULT 'open',-- open|accepted|rejected
    PRIMARY KEY (item_type, item_key, candidate_faculty_id)
);

CREATE TABLE IF NOT EXISTS honor (
    faculty_id   TEXT NOT NULL REFERENCES faculty(faculty_id),
    award_name   TEXT NOT NULL,
    year         TEXT,
    source       TEXT NOT NULL,
    designation  TEXT,                           -- VT label: Prestigious|Highly Prestigious
    nrc_award    TEXT,
    nrc_designation TEXT,
    PRIMARY KEY (faculty_id, award_name, year, source)
);

CREATE TABLE IF NOT EXISTS opportunity (
    opp_id           TEXT PRIMARY KEY,           -- '<source>:<native id>'
    source           TEXT NOT NULL,
    number           TEXT,
    title            TEXT NOT NULL,
    agency_code      TEXT,
    agency           TEXT,
    program          TEXT,                       -- CFDA/ALN program titles
    description      TEXT,
    eligibility_text TEXT,
    applicant_types  TEXT,                       -- JSON list of {id, description}
    status           TEXT,                       -- posted|forecasted|closed
    open_date        TEXT,
    close_date       TEXT,                       -- ISO date, NULL when rolling/none
    close_date_text  TEXT,
    award_ceiling    REAL,
    award_floor      REAL,
    estimated_funding REAL,
    num_awards       INTEGER,
    career_stage     TEXT,                       -- parsed restriction, JSON
    limited_submission INTEGER DEFAULT 0,
    limited_submission_note TEXT,
    url              TEXT,
    raw_json         TEXT,
    fetched_at       TEXT
);

CREATE TABLE IF NOT EXISTS embedding (
    item_type  TEXT NOT NULL,                    -- pub|award|opp
    item_id    TEXT NOT NULL,
    model      TEXT NOT NULL,
    text_hash  TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    vector     BLOB NOT NULL,                    -- float32 little-endian
    PRIMARY KEY (item_type, item_id, model)
);

CREATE TABLE IF NOT EXISTS match_run (
    run_id     TEXT PRIMARY KEY,
    opp_id     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    method     TEXT NOT NULL,                    -- llm:<model> | heuristic
    params     TEXT
);
CREATE TABLE IF NOT EXISTS match_result (
    run_id      TEXT NOT NULL REFERENCES match_run(run_id),
    faculty_id  TEXT NOT NULL REFERENCES faculty(faculty_id),
    rank        INTEGER NOT NULL,
    sim_score   REAL NOT NULL,
    fit_score   REAL,
    rationale   TEXT,
    citations   TEXT,                            -- JSON list of item ids (pub_id / award_id)
    flags       TEXT,                            -- JSON list, e.g. limited submission
    PRIMARY KEY (run_id, faculty_id)
);
CREATE TABLE IF NOT EXISTS match_exclusion (
    run_id     TEXT NOT NULL REFERENCES match_run(run_id),
    faculty_id TEXT NOT NULL REFERENCES faculty(faculty_id),
    reason     TEXT NOT NULL,
    PRIMARY KEY (run_id, faculty_id)
);

-- Recorded unavailability (sabbatical, leave, administrative role); team building treats it as input.
CREATE TABLE IF NOT EXISTS faculty_unavailability (
    faculty_id  TEXT NOT NULL REFERENCES faculty(faculty_id),
    start_date  TEXT NOT NULL,
    end_date    TEXT NOT NULL,
    reason      TEXT NOT NULL,
    PRIMARY KEY (faculty_id, start_date)
);

-- Team builds (archived so a user can leave and return). One row per build; the full
-- result, run log and dissent record live in JSON columns.
CREATE TABLE IF NOT EXISTS team_build (
    build_id        TEXT PRIMARY KEY,
    parent_build_id TEXT,                        -- set for revisions requested from chat
    opp_number      TEXT NOT NULL,
    opp_version     INTEGER NOT NULL,
    opp_title       TEXT,
    status          TEXT NOT NULL,               -- extracting|awaiting_confirmation|running|complete|abstained|aborted|failed
    stale           INTEGER NOT NULL DEFAULT 0,  -- 1 when the solicitation was amended after this build
    needs_review    INTEGER NOT NULL DEFAULT 0,  -- 1 when the dissent record is non-empty
    user_prompt     TEXT,
    pinned          TEXT,                        -- JSON list of faculty ids held fixed
    excluded        TEXT,                        -- JSON list of faculty ids removed by the user
    extraction      TEXT,                        -- JSON: both extractions + diff
    requirements    TEXT,                        -- JSON: confirmed requirement set
    result          TEXT,                        -- JSON: team, claims, dissent, abstention
    run_log         TEXT,                        -- JSON: calls, ids, optimizer io, label map
    progress        TEXT,                        -- JSON list of stage events
    chat            TEXT,                        -- JSON list of {role, content}
    cost_usd        REAL,
    elapsed_s       REAL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_build_opp ON team_build(opp_number, opp_version);

-- Coverage-judge cache, keyed on solicitation version + requirement hash + faculty + judge.
CREATE TABLE IF NOT EXISTS coverage_cache (
    opp_number   TEXT NOT NULL,
    opp_version  INTEGER NOT NULL,
    req_hash     TEXT NOT NULL,
    faculty_id   TEXT NOT NULL,
    judge        TEXT NOT NULL,                  -- model id or 'rules'
    entries      TEXT NOT NULL,                  -- JSON list of coverage entries
    created_at   TEXT NOT NULL,
    PRIMARY KEY (opp_number, opp_version, req_hash, faculty_id, judge)
);

-- Support-judge verdicts, keyed on judge + prompt version + (claim, span, record title): a span is
-- judged once and every later build reuses the verdict, so withdrawals repeat across runs.
CREATE TABLE IF NOT EXISTS support_cache (
    key          TEXT PRIMARY KEY,               -- sha1 of judge, prompt version, claim, span, title
    judge        TEXT NOT NULL,
    supported    INTEGER NOT NULL,
    reason       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collector_state (
    source     TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT,
    updated_at TEXT,
    PRIMARY KEY (source, key)
);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=120)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    con.executescript(SCHEMA)
    _migrate(con)
    return con


# Columns added after the first release; CREATE TABLE IF NOT EXISTS does not add them to old files.
MIGRATIONS = {
    "faculty": [("h5_index", "INTEGER"), ("top_quartile_pct", "REAL"), ("metrics_refreshed_at", "TEXT")],
    "publication": [("author_keywords_source", "TEXT")],
}


def _migrate(con: sqlite3.Connection) -> None:
    for table, cols in MIGRATIONS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for name, typ in cols:
            if name not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
    con.commit()


def upsert(con: sqlite3.Connection, table: str, rows: Iterable[dict[str, Any]], key: list[str]) -> int:
    """INSERT ... ON CONFLICT(key) DO UPDATE — idempotent and valid on SQLite and Postgres."""
    n = 0
    for row in rows:
        cols = list(row)
        updates = [c for c in cols if c not in key]
        sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
               f"ON CONFLICT ({', '.join(key)}) DO "
               + (f"UPDATE SET {', '.join(f'{c}=excluded.{c}' for c in updates)}" if updates else "NOTHING"))
        con.execute(sql, [json.dumps(v) if isinstance(v, (list, dict)) else v for v in row.values()])
        n += 1
    return n


def set_state(con: sqlite3.Connection, source: str, key: str, value: str) -> None:
    con.execute("INSERT INTO collector_state (source, key, value, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT (source, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (source, key, value))


def get_state(con: sqlite3.Connection, source: str, key: str) -> str | None:
    r = con.execute("SELECT value FROM collector_state WHERE source=? AND key=?", (source, key)).fetchone()
    return r[0] if r else None
