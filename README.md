# vtgrants: faculty-to-grant matching for Virginia Tech

Ranks faculty as candidate PIs for an open funding solicitation. Every ranking comes with an
explanation: each candidate gets a fit score, a short rationale, and citations to specific
publications or past awards held in the local database. This pilot covers the **501 College of
Science people in `authors.csv`**.

```
authors.csv ─┐                     NSF Award API ─┐
publications ├─> faculty, pubs ──> NIH RePORTER ──┼─> awards ──> entity resolution ──┐
honors csv  ─┘        │            USAspending ───┘      (ORCID, name, dept,          │
                      │            ORCID ─────────────>   hire date, co-authors,      │
                      └─> OpenAlex (IDs + ORCID via DOIs)  topic; review queue)       │
Grants.gov ─> opportunities ─> eligibility rules ─────────────────────────────────────┤
                                                                                      v
             embeddings (Qwen3-Embedding-4B @ ARC) ─> recency-weighted profiles ─> hard filters ─> top-N
             ─> ARC LLM rerank with cited evidence (or heuristic) ─> co-PI suggestions ─> CSV / Streamlit
```

## Grant team builder (`src/vtgrants/teams/`)

Implements `mid_term_project_reqs_and_arch_jonahs23_revised.qmd`: for a grants.gov solicitation,
build the smallest acceptable team of College of Science faculty, with a data-backed leader, cited
justification, and a dissent record. Requirement numbers (R1–R42) below refer to that document.

```
Streamlit UI ──HTTP──> FastAPI orchestrator (teams/api.py, teams/pipeline.py) ── the only caller of anything
                         │
  extract  ──> two extractors (family A, family B), spans checked, field-by-field diff ──> user confirms
  retrieve ──> deterministic queries per competency + topics + solicitation (+1 LLM rewrite), per-author cap
  graph    ──> metrics, PI/award history, availability, co-authorship ties
  coverage ──> one candidate per call, fixed rubric, fresh context; code verifies span + author link
  draft    ──> CP-SAT optimizer ║ LLM team builder (blind to each other) ──> draft-a / draft-b (seeded)
  critique ──> skeptic on the other family tries to falsify; code confirms what it can   ┐ ≤ 3 rounds
  verify   ──> constraints, minimality, provenance, confirmed findings; code picks winner ┘
  write    ──> claims (member, text, record id, quoted span); numbers come from the DB
  validate ──> span verbatim, held-out author-link check, number check, held-out support judge
  archive  ──> team_build row: team, claims, dissent record, run log, cost, progress
```

### Design: retrieval choice and how recommendations stay reproducible, explainable and rational

This section carries the argument of the design documents (`mid_term_project_plan.qmd`, issues
1–24, and `grant_team_builder_architecture.qmd`) into the code as delivered. Issue numbers below
refer to those documents.

**Retrieval: hybrid, with a factual graph rather than GraphRAG.** Retrieval works in three layers,
each answering a different question.

1. **Dense vector retrieval** (`retrieval.py`). It answers "whose work is about this?". The
   publication and award texts are embedded with Qwen3-Embedding-4B, served by ARC. Each query is
   one confirmed competency, the topic areas, or the whole solicitation, plus one LLM rewrite. The
   rewrite is added as an extra query and never replaces the others, so a bad rewrite can only add
   noise (Issue 4).
2. **Keyword channel and query expansion over the keyword graph.** These bridge program-office
   wording and researchers' own terms (Issue 2). Phrases of a query that are faculty keywords, and
   keywords shared by the top first-pass matches, are added to the query. The expanded text is
   embedded again, and publications carrying those keywords are fused with the dense ranking by
   reciprocal rank. Only author-assigned keywords count as quotable evidence; indexer and
   classifier keywords only help find papers.
3. **A graph of recorded facts** (`graph.py`). It holds authorship, PI/co-PI award roles,
   co-authorship and unavailability, and it is walked *after* retrieval for three things:
   - the metrics the optimizer uses: h5, recency, top-quartile share and prior PI awards;
   - the collaboration context the LLM drafter reads;
   - the held-out provenance check: a cited record must be linked in the graph to the member it is
     cited for (Issue 21).

Similarity only decides who enters the pool. The pool is filled round-robin across queries, with a
per-author cap, so one prolific author cannot crowd out a specialist (Issues 1, 3).

This is **hybrid** retrieval, not plain RAG and not GraphRAG:

- **Plain RAG**, meaning one embedding query and the top-k chunks into a prompt, fails three ways
  here:
  - Solicitation prose and abstracts use different vocabulary (Issue 2).
  - Top-k favours prolific authors (Issue 1).
  - "Similar to the call" is not "can do the work" (Issue 3).
- **GraphRAG** would have an LLM extract entities and relations and summarize communities. That
  would put model-made edges and uncitable summaries exactly where this system needs facts. The
  edges here already exist as records: the roster, the Scopus authorship, and the NSF/NIH award
  roles resolved at ingest with a human review queue (Issue 5). A hallucinated co-author or award
  edge would corrupt the deterministic optimizer and the leader rule, which nothing downstream can
  detect. A community summary has no verbatim span to cite (R24).

The design sketch named ChromaDB. The delivered code searches exact cosine over numpy arrays
stored in SQLite instead. At ~13k vectors this takes milliseconds, and it removes
approximate-nearest-neighbour ordering as a source of non-determinism (Issue 13).

**Reproducible** (R29, R30). Each of the four sources of non-determinism in Issue 13 is handled
separately, and each repeatable LLM judgment is cached by a key over exactly its inputs.

- *Sampling.* Every LLM call runs at temperature 0 with a seed. The extracted requirements are
  reused per (solicitation version, prompt, models, document text). Coverage verdicts are cached
  per (faculty, competency, evidence-record hash). Support verdicts are the majority of 3 votes,
  and a verdict is cached only when the votes have a strict majority.
- *Embeddings.* ARC returns slightly different vectors for the same text, by about 1e-3. Each
  query vector is therefore stored by its exact text and reused (TEAM_CONSISTENCY.md L9).
- *Order.* The pool is sorted by canonical faculty id before any model sees it (Issue 9). The
  draft labels come from a shuffle seeded on the build id.
- *Solver.* CP-SAT runs on one worker with a fixed seed and three objectives in sequence:
  1. fewest members;
  2. the highest score plus evidence;
  3. a lexicographic tie-break on faculty id.

  So equal-objective teams never alternate.

Measured result: seven solicitations, each built twice from scratch, gave the same candidate pool,
evidence and team on both passes (TEAM_CONSISTENCY.md). `test_build_is_reproducible` and the
consistency tests check this offline.

**Explainable** (R14, R24–R26, R41). Every recommendation carries its own reasons.

- *Claims.* Every claim is a (member, text, record id, verbatim span) tuple. The validator in
  `justify.py` checks two things: the span occurs in the record, and the record is linked to that
  member in the graph. A judge from the other model family then checks that the span supports the
  claim. In the UI, "Show source text" highlights the span inside the record.
- *Numbers.* Numbers are templated from the database, with the refresh date shown. Any number in
  generated prose must match a stored metric or the cited span, or the output is blocked.
- *Proof.* The optimizer returns a feasibility proof: which member covers each competency, the
  size limit and its basis, and that no member is removable.
- *Leader.* The leader rule (prior PI awards, then seniority, h5, citations) reports the signal
  that decided it.
- *Dissent.* Disagreements between the drafts, unresolved critic findings, extractor disagreements
  and stand-ins are kept in a **dissent record**, not dropped at the round cap. A non-empty record
  flags the build for review.
- *Chat* (`chat.py`). It answers from the archived run record, not from memory (Issue 8). Questions
  about a named non-member are answered deterministically by applying the selection rule, for
  example "covered the same competency, but the team that includes them is larger / scores
  lower". Other questions go to the model with the record, which it must not go beyond. Change
  requests are parsed in code and re-run selection; they are never edited by the model.

**Rational** (R18–R23, R35–R39). Models judge only narrow, checkable questions; code makes the
decisions.

- *Model judgments.* The coverage judge sees one candidate in a fresh context and grades each
  competency on a fixed 0–3 rubric with a quoted span. Only level ≥ 2 with a verified span counts
  as covered (Issue 23).
- *Objective.* The objective is stated and configurable, not a model preference (Issue 6):
  1. the smallest team that covers every required competency (any one of an any-of group) with a
     PI-eligible member within the size limit;
  2. then the configured contributor score (`VTGRANTS_TEAM_WEIGHTS`, h5 0.4 / recency 0.3 /
     top-quartile 0.3) plus an evidence term (`VTGRANTS_EVIDENCE_WEIGHT` per rubric level of each
     covered competency).
- *Abstention.* A code gate abstains when a competency is uncovered, no member is PI-eligible, or
  no draft passes (Issue 11).
- *Review.* An LLM drafter on the same inputs, blind to the optimizer's draft, is a second
  independent proposal (Issue 18). A critic from the other model family reviews anonymized,
  prose-free drafts. It may only post findings that code can check, and never edits a team
  (Issues 10, 19, 20).
- *Selection.* `Problem.check` (the verifier), not agreement between agents, picks the winning
  draft.
- *Deliberation.* The critique loop is kept only if the held-out evaluation shows that it beats
  the optimizer alone at the same budget (Issue 24): `VTGRANTS_DELIBERATION=auto` follows
  `data/eval/deliberation_decision.json`.

### Running it

```bash
python app.py                           # one command: starts the API and the UI, opens the browser
```

`app.py` finds or creates `.venv` (first run: `pip install -e ".[ui]"`), starts the FastAPI
service (default :8000) and waits until it is healthy, then starts the Streamlit UI (default :8501,
or the next free port), and stops both on Ctrl+C. Options: `--no-browser`, `--api-port`, `--ui-port`.
It needs `data/vtgrants.sqlite`; LLM settings come from `.env` (copy `.env.example`).

**On another machine (macOS / Linux).** The database and the LSA vectors are stored with Git LFS.
Install Git LFS first (macOS: `brew install git-lfs`), then:

```bash
git lfs install
git clone git@github.com:Jonah-Schep5/agentic-midterm.git && cd agentic-midterm
cp .env.example .env        # then fill in the ARC keys
python3 app.py              # Python 3.11+; the first run creates .venv and installs dependencies
```

If `data/vtgrants.sqlite` is only a few hundred bytes, LFS did not download it; run `git lfs pull`.

**Using the app.** The UI has five tabs:
1. **Solicitations.** Filter by keyword, agency, program area, due-date range and award size, or
   include closed (archived) records. **Refresh from grants.gov** harvests new and amended records
   and reports how many were added, amended and archived. Selecting a row picks the grant.
2. **Build team.** Starts a build, then shows the two extractions side by side, with disagreements
   highlighted, for you to confirm or edit. It shows live progress, and then the team: roles,
   leader and the deciding signal, metrics with their refresh date, cited claims ("Show source
   text" highlights the quoted span), the feasibility proof and the dissent record.
   Under the team is the chat box for follow-up questions, such as "why is X on the team?", "why
   not Y?", "who else was considered?" or "explain the leader choice". It also takes changes, such
   as "leave out X", "replace X with Y", "add Y" or "build a completely different team". A change
   re-runs selection, with the kept members pinned, and archives the result as a child build.
3. **Archived teams.** Every past build with STALE and REVIEW flags, Markdown and JSON export, and
   the same chat box.
4. **Faculty.** Browse metrics, refresh dates and recorded unavailability. Unavailability is
   recorded with `vtgrants team unavailable`.
5. **Entity review queue.** Shows the ambiguous PI-to-faculty links. Decide them with
   `vtgrants review`.

**`.env` keys** (copy `.env.example` to `.env`; never commit `.env`):

| Key | Needed for | Notes |
|---|---|---|
| `ARC_LLM_BASE_URL` | LLM path | an `*.arc.vt.edu` OpenAI-compatible base URL; ARC refuses calls from off the VT VPN |
| `ARC_LLM_API_KEY` | LLM path, embeddings | also used for `/embeddings` unless `ARC_EMBED_API_KEY` is set |
| `VTGRANTS_MODEL_A`, `VTGRANTS_MODEL_A_FAMILY` | LLM path | used here: `vt-arc-llm` / `deepseek` |
| `VTGRANTS_MODEL_B`, `VTGRANTS_MODEL_B_FAMILY` | LLM path | used here: `GLM-5.3` / `glm`; must be a different family from A (R27) |
| `VTGRANTS_EMBED_MODEL` | retrieval | `arc:Qwen3-Embedding-4B` (the stored vectors were made with it) |
| `VTGRANTS_CONTACT_EMAIL` | harvesting | sent in the User-Agent to grants.gov, NSF, NIH and OpenAlex |
| `OPENALEX_API_KEY`, `ELSEVIER_API_KEY` | optional | data collectors only |
| `ANTHROPIC_API_KEY` | optional | only for the opt-in `--rerank claude`; the single-PI rerank otherwise uses ARC |
| `VTGRANTS_TEAM_WEIGHTS`, `VTGRANTS_EVIDENCE_WEIGHT`, `VTGRANTS_SUPPORT_VOTES`, `VTGRANTS_MAX_*`, … | optional | tuning knobs, documented with their defaults in `.env.example` |

The app starts with or without these keys. With the ARC keys left blank, builds use the
deterministic stand-ins described below, and retrieval uses the lexical channel only. With the
keys set but the machine off the VT VPN, `/health` reports "LLM path: degraded" with ARC's refusal
message. Builds then fail at retrieval and say why, because the query embeddings come from ARC.
Connect to the VPN before building.

The individual commands:

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[ui]" pytest   # (or: uv sync --all-extras)
vtgrants collect roster                 # loads h5 / top-quartile % / refresh date (R6, R7)
vtgrants solicitations seed             # build the JSON stores from the HTTP cache (offline), or:
vtgrants solicitations refresh          # harvest grants.gov; prints added / amended / archived (R1-R4)
vtgrants solicitations list "math" --due-to 2026-12-31
vtgrants team build PD-16-1271          # whole build, auto-confirming requirements; Markdown export
vtgrants team list / show <id> [--fmt progress|json] / chat <id> "Replace X with Y"
vtgrants team unavailable F-xxxx 2026-08-15 2027-05-15 "sabbatical"
vtgrants team evaluate --n 12           # R33/R42 evaluation -> data/eval/team_eval.json
vtgrants serve                          # FastAPI on :8000
streamlit run app/streamlit_app.py      # UI; talks only to the API (VTGRANTS_API_URL)
```

**LLM configuration (R27).** Set `ARC_LLM_BASE_URL`, `ARC_LLM_API_KEY` and two models with
**different** families (`VTGRANTS_MODEL_A[_FAMILY]`, `VTGRANTS_MODEL_B[_FAMILY]`) in `.env`. The
endpoint must be an `*.arc.vt.edu` host. Roles are bound to families in code (`teams/llm.py`):
A = extractor A, rewriter, coverage judge, team builder, writer, chat; B = extractor B, skeptic,
support judge. Without this configuration every build still runs, using deterministic stand-ins
(rules extractor, rules coverage judge, greedy second drafter, template writer, no critic), and
each build's dissent record names what was degraded (R31). The tests use a scripted two-family
backend. The live path has been run against ARC, with DeepSeek (`vt-arc-llm`) as family A and
`GLM-5.3` as family B, on seven solicitations; the results are in TEAM_CONSISTENCY.md.

**Keyword layer.** Publications are linked to keyword nodes (`keyword`, `publication_keyword`),
and every edge records who assigned the keyword: the authors (Scopus export, Europe PMC,
ScienceDirect), an indexer (Scopus index keywords, MeSH) or OpenAlex's classifier. Retrieval
expands each research-competency query with faculty keywords (phrases of the query that are
keywords, plus keywords shared by the best first-pass matches of at least two faculty members),
embeds the expanded text again, and fuses a keyword channel with the embedding ranking
(`VTGRANTS_EXPANSION_TERMS`, `VTGRANTS_KEYWORD_WEIGHT`, `VTGRANTS_KEYWORD_MIN_SCORE`). Only
author keywords are part of a record's quotable text; indexer and classifier keywords find and
connect papers but never count as evidence that someone covers a competency. Extracted
competencies are tagged `research` (expertise a publication record can show) or `process`
(pilot data, innovation, translation); process requirements stay in the requirement set but
drive no query and no coverage check. The user can change the tag at confirmation. Research
competencies that share a `group` label are alternatives (a program that "supports research in
A, B or C"): the team must cover at least one of them, and the optimizer, verifier, drafter and
critic all apply that rule. Groups come from either extractor and are editable at confirmation.

LLM roles run with capped reasoning: `VTGRANTS_NO_THINKING_ROLES` (thinking off: coverage judge,
rewriter, writer, drafter), `VTGRANTS_REASONING_EFFORT` (critic, support judge and both extractors at
`low`; at full effort GLM spent its whole output budget reasoning over a full announcement), and
`VTGRANTS_LLM_CALL_TIMEOUT_S` (wall-clock cap per call, 240 s; `VTGRANTS_LLM_ROLE_TIMEOUTS` gives the
extractors 480 s). The cap is also the call's read timeout, since GLM sends nothing while it reasons. The two extractors run concurrently.
If the critic fails in a round, every cited span of that round's drafts is re-checked by code and
the support judge instead, so no draft passes with less scrutiny than an earlier round's. A build
in which no stage had a model's judgment (all deterministic stand-ins) is marked `rules_only`,
flagged RULES-ONLY in the archive and the export, and should be read as a keyword-match shortlist.
`/health` also probes the endpoint once a minute: ARC refuses every call from off the VT VPN, and
the UI then shows "LLM path: degraded" with the refusal message rather than "available".

**Full announcement and repeat builds.** grants.gov's record holds only a ~2 KB synopsis, so the
first build of a solicitation version also fetches the full announcement (`teams/fulltext.py`):
the grants.gov "Full Announcement" attachment when there is one (all NIH NOFOs, most PDFs),
otherwise the agency page the synopsis links to (NSF). HTML, PDF and Word are converted to text;
only the scope and eligibility sections are kept (submission instructions, review procedures and
award administration are dropped), capped at `VTGRANTS_FULL_TEXT_MAX_CHARS` (30,000), and cached
per version in `solicitation_fulltext`. An agency page that only repeats the synopsis, a PDF with
no readable text layer, or a failed download leaves the build on the synopsis, and the build's
`full text` step says which (`VTGRANTS_FULL_TEXT=0` turns this off). Builds then reuse the last
clean extraction of the same solicitation version, extraction prompt, models and document text,
so repeated builds of one grant start from the same requirements; "Re-extract the requirements"
in the UI (`fresh_extraction` in the API) asks both models again.

### Where each requirement lives

| Req | Implementation | Checked by |
|---|---|---|
| 1-4 | `teams/solicitations.py`: open/closed JSON stores keyed (number, version), no re-fetch of held records, amendments as new versions, archive on close date, generation-pointer commit | `test_store_refresh_no_refetch_amendment_archive_and_atomic_failure` |
| 5 | Scopus export loader + `collectors/elsevier.py` (Scopus API; not verified live), `teams/graph.py` over authorship/award edges, embeddings as the vector store | existing tests |
| 6-8 | `faculty.metrics_refreshed_at`, roster table, canonical `faculty_id`, review queue | `test_api_flow` |
| 9 | per-host rate limits (`http.py`), keys only from env and sent as headers, exports carry spans not abstracts | — |
| 10-11 | orchestrator is the only caller; agents get read-only `query_publications`; UI uses only the API | `test_api_flow` |
| 12-16 | filters, archived builds + stale flag, chat with pinned re-run, export, progress/elapsed/cost | `test_chat_answers_from_record_and_revision_reruns_selection`, `test_api_flow` |
| 17, 34 | `teams/extract.py`: two extractions, verbatim span checks, conservative field-by-field merge, user confirmation | `test_dual_extraction_diff_is_field_by_field_and_conservative`, `test_llm_pipeline_two_families_anonymized_and_logged` |
| 18-20, 22 | `teams/constraints.py` (`Problem.check`, `removable`, `metric_score`), `teams/optimizer.py` (CP-SAT: min size, then score, then canonical id) | optimizer tests |
| 21 | `choose_leader`: prior PI awards, then seniority, h5, citations; reports the deciding signal | `test_leader_rule_names_deciding_signal` |
| 23 | `Abstain` paths: uncovered competency, no PI-eligible member, institution exclusion, no draft passes in 3 rounds, validation failure | `test_abstains_on_uncovered_competency_and_ineligible_institution` |
| 24-26 | `teams/justify.py` validator; claims + spans archived; UI "Show source text" highlights the span | `test_degraded_build_end_to_end`, `test_planted_errors.py` |
| 28 | `BuildBudget` (calls, retrieval calls, dollars) checked before every call; 3-round cap | `test_budget_cap_aborts_with_partial_explanation` |
| 29-30 | temperature 0 + seed, canonical candidate order, deterministic solver, sequential stages | `test_build_is_reproducible`, `team evaluate` stability |
| 32 | `team_build.run_log` | `test_llm_pipeline_two_families_anonymized_and_logged` |
| 35 | `teams/coverage.py` | — |
| 36-39 | `teams/drafting.py`, `teams/review.py` | `test_llm_pipeline_two_families_anonymized_and_logged`, `test_drafter_obeying_injected_instruction_is_not_released` |
| 40 | `teams/plants.py`; CI tests; sampled canary (`VTGRANTS_CANARY_RATE`) blocks release if a plant leaks | `test_planted_errors.py` |
| 41 | dissent record in result, UI and export; non-empty -> `needs_review` | `test_degraded_build_end_to_end` |
| 33, 42 | `teams/evaluation.py`: held-out funded teams (test split), negatives, optimizer-only vs full vs single-agent vote, flip rates, stability; writes the deliberation decision the orchestrator follows in `auto` mode | `vtgrants team evaluate` (EVAL.md §5) |

**Build harness guardrails.** `.claude/settings.json` denies coding-agent edits to `tests/**` and
`src/vtgrants/teams/plants.py`, and a Stop hook runs the test suite. Held-out evaluation cases
(`split_of(award_id) == "test"`) are never used to tune prompts or weights.

**Team-builder assumptions.** Postdocs are not placed on teams; size limit = min(stated cap,
`VTGRANTS_MAX_PERSONNEL`, budget ceiling / `VTGRANTS_COST_PER_MEMBER`) because salary data is not
available; availability = recorded unavailability or more than `VTGRANTS_MAX_ACTIVE_AWARDS` active
linked awards (the real effort data is not available — see the design document's open questions).

## Setup

```bash
# Python 3.11+ and uv (https://docs.astral.sh/uv/)
cp .env.example .env            # set VTGRANTS_CONTACT_EMAIL (required by API etiquette)
uv sync --all-extras            # extras: embed (sentence-transformers, CPU torch), llm (anthropic), ui (streamlit)
# On WSL with the repo on /mnt/*, put the venv on the Linux filesystem (much faster):
#   export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/vtgrants
```

`.env` keys: `VTGRANTS_CONTACT_EMAIL`, optional `OPENALEX_API_KEY`, the ARC keys of the team
builder (`ARC_LLM_BASE_URL`, `ARC_LLM_API_KEY`, `VTGRANTS_MODEL_A[_FAMILY]`, `VTGRANTS_MODEL_B[_FAMILY]`;
they turn on the LLM rerank, and without them the heuristic rerank is used), `VTGRANTS_EMBED_MODEL` (default `arc:Qwen3-Embedding-4B`, served by VT ARC at
`{ARC_LLM_BASE_URL}/embeddings`; `ARC_EMBED_BASE_URL` / `ARC_EMBED_API_KEY` override the endpoint and
key; `BAAI/bge-small-en-v1.5` still works locally with the `embed` extra),
`VTGRANTS_LEXICAL_MODEL` / `VTGRANTS_LEXICAL_WEIGHT` (default `lsa-256` / 0.3; set the weight to 0
for dense-only), `VTGRANTS_TODAY` (pins "today" for reproducible runs).

## Run everything

```bash
uv run vtgrants collect local                    # roster + Scopus publications + honors (local files)
uv run vtgrants collect openalex                 # OpenAlex author IDs + ORCID iDs (~34 requests)
uv run vtgrants collect nsf --start-year 2012    # ~1.6k VT awards, ~3 min
uv run vtgrants collect nih --start-year 2012    # ~600 projects
uv run vtgrants collect orcid                    # ORCID fundings for faculty with an iD
uv run vtgrants collect usaspending --max-pages 3 # optional; ~30 s/page; no PI names (see gaps)
uv run vtgrants collect grantsgov                # ~900 posted opportunities VT can apply to, ~8 min first time
uv run vtgrants collect keywords                 # keyword graph from the Scopus author/index keywords (no network)
uv run vtgrants collect keywords-europepmc --max-calls 400  # author keywords + MeSH for papers missing keywords
uv run vtgrants collect keywords-elsevier         # Elsevier author keywords (needs ScienceDirect entitlement)
uv run vtgrants collect keywords-openalex --max-calls 450   # OpenAlex keywords + topics, every paper with a DOI
uv run vtgrants resolve                          # link PIs to faculty; ambiguous -> review queue
uv run vtgrants review                           # list queue;  review '<key>' --accept F-xxxx | --reject
uv run vtgrants embed                            # dense (~13k items, ~20 min CPU first time, incremental) + LSA (~1 min)
uv run vtgrants opportunities "mathemat"         # find an opportunity id
uv run vtgrants match --grant grantsgov:278447   # rank; writes data/matches/<id>.csv
uv run vtgrants evaluate                         # backtest recall@5/10/20
uv run streamlit run app/streamlit_app.py        # browse runs, evidence links, exclusion log
uv run pytest                                    # offline tests (recorded fixtures only)
```

Every collector is resumable and idempotent. HTTP responses are cached under `data/http_cache/`, and
writes are upserts on natural keys. Re-running a step replays from disk and fetches only what is
missing. Grants.gov search results are cached per day.

## How matching works

1. **Hard filters** (`eligibility.py`), each exclusion logged with its reason in `match_exclusion`:
   - deadline already passed (rolling or no-deadline calls pass, with a flag)
   - Grants.gov applicant types exclude public higher-ed institutions
   - eligibility text restricts to HBCUs, TCUs, MSIs, 2-year colleges, or EPSCoR jurisdictions
   - career stage: title rules (CAREER, K99, postdoctoral fellowships, Mid-Career, dissertation
     awards) and explicit text rules ("must be an untenured…")
   - default PI eligibility: postdocs excluded unless the call targets postdocs (**assumption,
     see below**)
   - Flags only (not exclusions): limited submission, citizenship wording, cost sharing,
     eligibility stated only in text.
2. **Faculty profile** (`index.py`): publications from the last 7 years, plus funded NSF/NIH
   award abstracts weighted 1.5×, with exponential recency decay (τ = 4 years for papers, 5 for
   awards). Faculty with nothing recent fall back to older work. Two evidence types are
   down-weighted because they are weak signals of research fit:
   - conference/workshop/travel/REU awards (0.3×);
   - education/training-genre papers and awards, for research solicitations only (0.25×;
     `genre.py`, see EVAL.md §3).
3. **Grant embedding**: title + program (CFDA/ALN titles) + description, with submission-logistics
   paragraphs removed. NSF's boilerplate sentence is stripped from award abstracts.
4. **Score**: two channels blended 0.7 / 0.3:
   - dense `Qwen3-Embedding-4B` (2560-d, via ARC's OpenAI-compatible `/api/v1/embeddings`), with the
     Qwen instruction prefix on the solicitation (query) side only. If the configured dense model has
     no stored vectors, retrieval falls back to the lexical channel and team builds say so. The §2–3
     numbers in EVAL.md were measured with the earlier `bge-small-en-v1.5` model;
   - lexical `lsa-256` (TF-IDF uni/bigrams → SVD), for exact technical terms.

   Each channel scores 0.5 · cos(profile, grant) + 0.5 · mean(top-3 item cosines). Honors add at
   most +0.02, a tie-breaker, never the main signal. Search is exact numpy: at ~13k vectors it takes
   milliseconds, so FAISS or sqlite-vss would only matter at university-wide scale, behind the same
   `score()` interface.
5. **Rerank** the top 20 (`rerank.py`):
   - LLM mode sends the solicitation and each candidate's five best evidence items, with IDs, to
     the ARC model on family A (role `reranker`, thinking off, through the team builder's client,
     so the call is budgeted, logged and its JSON validated). Evidence is passed as untrusted
     `<document>` blocks. The model returns a fit score (0–100), a 2–3-sentence rationale and
     citations. Any citation not in that candidate's evidence list is dropped and flagged, and a
     high score with no valid citation is capped at 49. A top-20 rerank takes about 50 s.
   - Heuristic mode (ARC not configured) writes an extractive rationale from the same evidence and
     says so in the text.
   - `--rerank claude` still calls the Anthropic API (`ANTHROPIC_API_KEY`, `VTGRANTS_RERANK_MODEL`).
     It is opt-in only and never used by `auto`.
6. **Special cases**:
   - NSF CAREER excludes prior CAREER recipients (linked awards plus the honors table).
   - Topic-agnostic calls (CAREER, YIP) and umbrella calls ("… Research Programs", BAAs, NIH
     parent announcements) are flagged, because similarity is a weak signal there.
   - Placeholder close dates (e.g. 2076) are flagged.
7. **Co-PIs** (`--copis auto|always|never`): co-authors of the top 5 leads who sit in another
   department and also rank in the top 60. `auto` runs only for calls that mention
   interdisciplinary, convergence, interface, center, and similar terms.

Evaluation results and failure cases: **EVAL.md**.

## Data sources, terms, rate limits

| Source | Access | What we take | Limits and etiquette used |
|---|---|---|---|
| `authors.csv` (provided) | local | roster: name, rank, appointment, dept, hire date, Scopus ID | gender and collaboration % columns are **not loaded** |
| `publications.csv.zip` (provided Scopus export) | local | 21.5k works, abstracts, keywords, author IDs | Scopus export license applies to redistribution |
| `faculty_awards_matched.csv` (from `match_awards.py`) | local; source pages scraped by that script | VT prestigious awards + National Academies, NRC crosswalk | research.vt.edu robots.txt allows these pages (checked 2026-09-23) |
| OpenAlex `api.openalex.org` | free; optional key | author ID and ORCID via DOI batches (50 per call); optional recent works with inverted-index abstracts; classifier keywords and topics with scores (`keywords-openalex`) | **now metered in USD per day** (`x-ratelimit-limit-usd: 0.1` without a key, ≈ $0.001 per list call). Hence DOI batching; `openalex-works` has a `--max-calls` budget |
| NSF Award Search `api.nsf.gov/services/v1/awards.json` | no key | VT awards with PI, co-PI, abstract, program, dates, amount | 25 per page, 1-based offset, queried per start year; 0.5 s spacing |
| NIH RePORTER `api.reporter.nih.gov/v2/projects/search` | no key | VT projects per fiscal year, merged by core project number | NIH asks for ≤ 1 req/s; 500 per page |
| USAspending `api.usaspending.gov` | no key | non-NSF/NIH assistance awards to VT | no PI names, so these can't be linked to faculty |
| ORCID public API `pub.orcid.org/v3.0/{id}/activities` | no key | funding summaries with grant numbers (ORCID-first resolution) | 0.25 s spacing |
| Grants.gov `api.grants.gov/v1/api/search2`, `fetchOpportunity` | no key | posted opportunities with eligibility codes 06/25/99, full synopsis | 0.5 s spacing. The Simpler.Grants.gov API needs a key; add it as another `OpportunitySource` |
| Europe PMC `www.ebi.ac.uk/europepmc/webservices/rest/search` | no key | author keywords as printed in the article, MeSH headings (biomedical papers only) | 25 DOIs per request; 0.2 s spacing |
| ScienceDirect Article Retrieval `api.elsevier.com/content/article/doi/` | `ELSEVIER_API_KEY` + institutional entitlement | author keywords of Elsevier articles | one DOI per request; refused (403) off the VT network without `ELSEVIER_INSTTOKEN`, and the collector then stops |
| Publisher web pages | **not scraped** | – | most papers without Scopus keywords come from journals that print no keyword section (APS, ACS, Nature, Science, PLOS); publishers block bots and forbid scraping |
| Google Scholar | **not used** | – | no API; terms forbid scraping |

Every request sends `User-Agent: vtgrants/0.1 (… mailto:$VTGRANTS_CONTACT_EMAIL)`. Retries use
exponential backoff on 429/5xx and honor `Retry-After`.

**API details verified against live responses on 2026-09-23** rather than from memory:
- OpenAlex VT institution `I859038795` (ROR 02smfhw86); the USD metering headers above
- NSF field names (`pdPIName`, `coPDPI` as "Name email", `fundProgramName`, `dirAbbr/divAbbr`, dates `MM/DD/YYYY`)
- the RePORTER org name `VIRGINIA POLYTECHNIC INST AND ST UNIV`
- Grants.gov `synopsis.responseDate` / `forecast.estApplicationResponseDate`, `applicantTypes` IDs

## Assumptions and items that need internal VT data

- **PI eligibility policy.** The code assumes postdocs cannot be PI without an exception, while
  research, instructional, and administrative faculty can (`eligibility.PI_ELIGIBLE_DEFAULT`).
  Confirm with the Office of Sponsored Programs.
- **Limited-submission status.** Grants.gov synopses rarely carry the limit; only 4 of 902
  opportunities were flagged. The real list is VT's internal limited-submission calendar.
- **Sponsored-programs proposal history.** Declined and pending proposals, and non-NSF/NIH awards
  with PI names (DoD, DOE, USDA, foundations). Public USAspending data has no PI field.
- **Faculty-supplied keywords and research statements.** These would help people whose
  publications don't reflect what they want to do next.
- **University-wide roster.** Only College of Science is loaded. So 3,027 NSF/NIH PI/co-PI records
  (mostly other colleges) have `no_candidate`. A same-name person in another college could be
  wrongly linked to a CoS person; the hire-date, department, topic, and email checks guard against
  this, but a full HR roster would remove the risk.
- **Career stage** is derived from rank and appointment type. NIH Early Stage Investigator status
  needs the terminal-degree date, which we don't have.

## Known gaps and limitations

- The roster is the provided HR/SciVal export, not a scrape of the public directory, so the
  directory's terms don't come into play. Emails aren't in the roster; NSF PI emails are used only
  as a negative signal (non-VT address).
- The Scopus export ends in early 2026. `collect openalex-works` can add newer works but is
  budget-capped.
- The roster assigns one Scopus ID to two people (Iliescu, Driscoll). Authorships are split by name
  and the collision is flagged (`scopus_id_shared`).
- The backtest's `abstract` mode is optimistic (the award text was written by the PI); `program`
  mode is the better proxy. See EVAL.md.
- Rerank without ARC configured is extractive and does not reason about fit beyond similarity.

## Layout

```
src/vtgrants/
  cli.py            typer CLI
  config.py http.py db.py names.py
  collectors/local.py      roster, Scopus export, honors
  collectors/openalex.py   IDs via DOIs, recent works, abstract reconstruction
  collectors/awards.py     NSF, NIH, USAspending, ORCID
  opportunities/base.py    OpportunitySource interface + Opportunity model
  opportunities/grantsgov.py
  eligibility.py genre.py resolve.py embed.py index.py rerank.py match.py evaluate.py
  collectors/elsevier.py   Scopus Search + Author Retrieval APIs
  teams/                   grant team builder (see "Grant team builder" above)
    settings.py schemas.py llm.py solicitations.py extract.py retrieval.py graph.py coverage.py
    constraints.py optimizer.py drafting.py review.py justify.py plants.py pipeline.py chat.py
    export.py evaluation.py api.py
app/streamlit_app.py       team-builder UI (API only)
app/legacy_match_app.py    the earlier single-PI ranking UI (reads SQLite directly)
tests/  (fixtures/ = trimmed real API recordings; build_fixtures.py regenerates them)
docs/schema.md  EVAL.md
```
