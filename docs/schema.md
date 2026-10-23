# Database schema

SQLite file: `data/vtgrants.sqlite` (override with `VTGRANTS_DB`). DDL lives in
`src/vtgrants/db.py` and is created on first connect.

**Moving to Postgres.** Tables use only `TEXT/INTEGER/REAL/BLOB` and write through
`INSERT ... ON CONFLICT (...) DO UPDATE`, which both engines support. To port: `BLOB` becomes `BYTEA`
(or `vector(384)` with pgvector), `PRAGMA` lines are dropped, and JSON-in-TEXT columns can become
`JSONB`. Dates are ISO-8601 strings (`YYYY-MM-DD`).

## Entities

```
faculty ─┬─< faculty_name_variant
         ├─< authorship >── publication
         ├─< award_person >── award
         ├─< honor
         └─< match_result / match_exclusion >── match_run >── opportunity
faculty ─< faculty_unavailability
team_build ─> (opp_number, opp_version) in the JSON solicitation stores
coverage_cache    (coverage-judge results per solicitation version / faculty)
review_queue      (candidate links awaiting a human decision)
embedding         (vectors for publication / award / opportunity rows)
collector_state   (resumability checkpoints + small per-source payloads)
```

### faculty
One row per roster person. `faculty_id` is `F-` + sha1(Scopus ID | normalized name)[:10], so it
stays the same across reloads of the same roster.

| column | notes |
|---|---|
| display_name, last_name, given_names | roster name; normalized lowercase ASCII tokens for matching |
| functional_title, rank, appointment_type, tenure, department, college, hire_date | from authors.csv |
| career_stage | derived: `early` (asst. prof.), `mid`, `senior`, `postdoc`, `research`, `instructional`, `admin`, `other` |
| scopus_id, scopus_id_shared | `scopus_id_shared=1` when the roster gives the same Scopus ID to more than one person (found: Iliescu / Driscoll) |
| orcid, openalex_id, openalex_confidence | assigned by `collect openalex` (DOI voting) |
| h_index, scholarly_output, citation_count | roster metrics; **not used for ranking** in `vtgrants match` |
| h5_index, top_quartile_pct | roster (SciVal) metrics; inputs to the team builder's configured score (R22) |
| metrics_refreshed_at | date the person's publications/metrics were last refreshed (roster load or `collect elsevier`); shown beside every metric (R6) |

Not stored on purpose: gender and collaboration percentages from authors.csv. They fall
outside the plan's allowed personal data.

### faculty_name_variant
Spellings seen for a person in a source (for example Scopus "Author full names"). Entity resolution
uses them.

### publication / authorship
`pub_id` = `scopus:<EID>` (from the export) or `openalex:W…` (from `collect openalex-works`).
`authorship.faculty_id` is set only when the author's Scopus ID belongs to a roster person. When the
roster shares a Scopus ID between two people, the author's name decides.

### keyword / publication_keyword / keyword_lookup
`keyword.kw_id` is the normalized phrase (lowercase, singular, single-spaced); `display` is the first
surface form seen. `publication_keyword.source` says who assigned the keyword: `author:scopus`,
`author:europepmc`, `author:elsevier` (chosen by the authors, and also kept in
`publication.author_keywords` with `author_keywords_source`), `index:scopus`, `mesh:europepmc`
(indexers), `openalex:keyword`, `openalex:topic` (classifier, with `score`). Only `author:*` keywords
are quotable evidence. `keyword_lookup` records every publication a backfill asked a source about,
found or not, so backfills resume without repeating requests.

### award / award_person
`award_id` = `nsf:<id>`, `nih:<core project num>` (fiscal years merged, amounts summed), or
`usaspending:<generated id>`. `award_person` holds each PI/co-PI name as published, plus the
resolution outcome:

| match_status | meaning |
|---|---|
| pending | not yet resolved |
| auto | confidence ≥ 0.85 and no competing candidate ≥ 0.5, so `faculty_id` is set |
| review | 0.5 ≤ confidence < 0.85, or competing candidates; `faculty_id` stays NULL and candidates go to `review_queue` |
| rejected | best candidate < 0.5 |
| no_candidate | no roster member has a compatible name (most VT PIs, since the roster covers only one college) |
| confirmed / rejected_manual | human decision made with `vtgrants review`; never overwritten by re-runs |

`match_basis` is a JSON list of the reasons behind the confidence (name strength, ambiguity,
hire date, NSF division vs. department, co-author overlap, topic similarity, ORCID).

### review_queue
One row per (item, candidate) for ambiguous links. `status`: open, accepted, or rejected.

### honor
From `faculty_awards_matched.csv` (VT prestigious-awards table and National Academies, crosswalked to
the NRC list). Used only as a small score bonus (≤ +0.02) and shown in the LLM prompt as a
tie-breaker.

### opportunity
`opp_id` = `<source>:<native id>`. Parsed fields: `close_date` (NULL for rolling deadlines;
`close_date_text` keeps the wording), `applicant_types` (JSON), `career_stage` (JSON
`{"allowed": [...], "basis": "..."}` or NULL), `limited_submission` + `limited_submission_note`.

### embedding
`(item_type, item_id, model)`: `item_type` is `pub`, `award`, or `opp`, and the vector is float32
bytes. `text_hash` makes re-embedding incremental.

### match_run / match_result / match_exclusion
Each `vtgrants match` call writes one run: the ranked faculty with `sim_score`, `fit_score`,
`rationale`, `citations` (JSON list of pub/award IDs, validated against the evidence), `flags`, and
one exclusion row per filtered-out faculty member with the reason.

### faculty_unavailability
Recorded unavailability (`vtgrants team unavailable F-… 2026-08-15 2027-05-15 "sabbatical"`). The team
builder never proposes someone unavailable today, nor anyone whose active linked awards exceed
`VTGRANTS_MAX_ACTIVE_AWARDS` (R20).

### team_build
One row per team build (R13, R26, R32). Keyed by `build_id`, stored against `(opp_number, opp_version)`,
`stale=1` once a refresh stores a newer version of that solicitation. JSON columns: `extraction` (both
extractions, the merged set, the diff, the canonical solicitation document), `requirements` (the
user-confirmed set), `result` (team, roles, leader and the signal that decided it, claims with record
ids and quoted spans, dissent record, abstention reasons, elapsed time, cost), `run_log` (every LLM call
with role, prompt version, model, family, tokens and cost; retrieved record ids; optimizer input and
output; anonymized drafts with the label map; critique and code checks; validation log; canary results),
`progress` (stage events) and `chat`. `parent_build_id` links a chat revision to its source build.

### coverage_cache
Coverage-judge output per (solicitation number, version, requirement hash, faculty, judge), so
re-builds and revisions do not re-pay for the same judgment.

## Solicitation JSON stores (outside SQLite)
`data/solicitations/open.<gen>.json` and `closed.<gen>.json`, published together by atomically
replacing `data/solicitations/CURRENT` (R1-R4). Records are keyed `"<number>|v<version>"`; earlier
versions are kept with `superseded_by`. The SQLite `opportunity` table is a mirror used by the
embedding index.

### collector_state
Checkpoints (`nsf/year:2019`, `nih/fy:2021`, …) plus the ORCID funding summaries per faculty
member (`orcid/fundings:<faculty_id>`), which resolution reads for ORCID-first matching.
