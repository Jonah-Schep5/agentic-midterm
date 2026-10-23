# Team consistency: local team builder vs. portal (portal.datasci.vt.edu:9590)

Date: 2026-10-20. Portal settings: VT ARC LLM, Prompt Optimization on, Limit to VT Faculty on, ensemble 3.
Local: `vtgrants.teams` API, models vt-arc-llm (DeepSeek) + GLM-5.3, deliberation on.
Math Biology closed on 2026-10-14, so its local builds ran on a second API with `VTGRANTS_TODAY=2026-10-01`.

## 1. Teams side by side

| Grant | Local team (today) | Earlier local builds | Portal team | Overlap |
|---|---|---|---|---|
| PD-22-7334 Mathematical Biology | run 1 **Childs**; runs 2-3 **Deng** (one-person teams, identical requirements) | Li (x12), Deng, Cimini, Johnson, Childs (Oct 7) | run 1: **Johnson** (lead), Ciupe, Childs, Jing Chen, Honghu Liu, Deng. run 2: **Childs** (lead), Johnson, Ciupe, Deng, Yingda Cheng, Jing Chen, Kraikivski | Childs and Deng are in both portal runs; Johnson in both. Li (the local optimizer's first pick) is never on the portal |
| PD-23-1242 Plasma Physics | **Farcas** (x2, identical) | Cheng (x3, Oct 7) | **Cheng** (lead), Tao Lin, Farcas, Kun Huang, Ming Chen, Cazeaux, Rudi, Simonetti | Both local picks (Farcas, Cheng) are portal consensus members (3/3 drafts) |
| PAR-25-112 Language Development (R01) | **Bell** (PI), Scarpa-Friedman, Calderwood, LaBarrie (x2, identical to Oct 8 build a022942f4bf7) | LaBarrie, Edgin, Panneton, Hickman (Oct 8, other extraction) | **Bell** (lead), Edgin, Panneton, Diaz, Hickman, Hanlon, LaBarrie, Scarpa-Friedman | Same lead; 3 of 4 local members; all 4 members of the other Oct 8 local team are also on it |

The team structures differ: the local optimizer minimizes team size, so it returns 1-4 people; the portal returns 6-8.
The overlap requirement holds on all three grants. Lead agreement holds on PAR-25-112 and on one of the two portal Math Bio runs.

## 2. Repeatability

| | Local | Portal |
|---|---|---|
| Math Bio | 2 of 3 runs identical (Childs / Deng / Deng) | 2 runs: 5 shared members, Jaccard 5/8 = 0.63, **lead changed** |
| Plasma | 2 of 2 identical | 1 run |
| PAR-25-112 | 2 of 2 identical (and identical to Oct 8) | 1 run that worked (first attempt failed, see P4) |

Local, Math Bio, three builds that reused the same extraction (2147bcb596b8): the **candidate pool (20), coverage matrix (74 verified
entries) and round-1 CP-SAT pick (Li, score 740) were identical**. Everything before deliberation is deterministic. The team diverges inside the critic loop.

## 3. Inconsistencies in the local team builder (and fixes)

### L1 (High): which evidence gets withdrawn depends on what the sampling critic happens to flag
Math Bio: in every run the critic flags Li's c5 span and the support judge withdraws it. In run 1 the critic also flagged Deng's
c9 span ("guide the design of wet-lab experiments") and the support judge withdrew it, so the team fell through to Childs.
In runs 2 and 3 nobody flagged that span, so Deng passed. Plasma: Cheng is the round-1 optimum every time; today's
critic flagged his c7 span and the build moved to Farcas. The support judge's verdicts are consistent. **Whether a span
is ever judged** is random.

**Implemented (2026-10-20):**
1. `review.SupportCache` + table `support_cache` (`db.py`): each support-judge verdict is stored under
   sha1(judge model, `SUPPORT_VERSION`, thinking mode, claim, span, record title) and reused by every later round and build.
   `support_judge(..., cache)` sends only uncached pairs to the model. A missing verdict is not cached.
2. Every round now runs `evidence_review` (provenance + support judge on every cited span of every draft) next to the
   critic and merges its confirmed span findings (`merge_reviews`). Scrutiny no longer depends on what the critic flags.
3. `apply_confirmed(..., labeled)` withdraws a matrix entry only when the rejected span is the entry's own span. A drafter
   that cites a different, bad span from the same record fails verification, but the matrix evidence stays.
4. `prereview()`: before round 1, covered entries whose own span was already rejected in an earlier build are withdrawn
   (cache lookups only), logged as `run_log.prereview` and as a coverage progress event. Repeat builds start from the
   reviewed matrix the earlier builds reached.
5. Bug found while verifying: `evidence_review` deduped cited spans by (member, record, competency) and ignored the
   span text. When the LLM drafter quoted a span non-verbatim, the provenance failure was attached to the optimizer draft
   too, even though that draft cited the correct span (run e24f688cef67 lost Deng this way). The review now keys on the span.

**Verified live (real models, VTGRANTS_TODAY=2026-10-01 for Math Bio):**

| | Before | After (first build fills the cache) | After the span-key fix |
|---|---|---|---|
| Math Bio | Childs, Deng, Deng | Deng, Deng, Childs | **Deng x4**, each decided in round 1, 45-61 s |
| Plasma | Farcas, Farcas | Farcas, Farcas | **Farcas** |

New tests (scratchpad `test_consistency.py`; `tests/` is write-protected for Claude, so copy it in yourself): span
judged without a critic finding, cached rejections applied before round 1, all span verdicts served from the cache on a
repeat build, a drafter's bad span keeps the matrix span, and the extractor retry.

### L2 (Medium): a degraded extraction forces the next run to re-extract with a different competency list
Run ca877d902e20: GLM returned invalid JSON after repair, so the extraction was marked degraded (6 competencies, DeepSeek + rules).
Reuse correctly skipped it, so the next build extracted again and got 9 competencies with different names. Any team
built in between used a different requirement set.
**Implemented (2026-10-20):** `extract()` retries an extractor once when it fails with invalid JSON after the in-call repair
(`_retryable`). It does not retry timeouts, which would add the whole call limit again, or access/unavailable errors, which would fail again.

### L3 (Medium): compound competencies make withdrawals borderline
"computational plasma physics **and** AI/ML methods" (Plasma c7): the support judge rejects Cheng's span because it covers only the
ML half. A borderline call like this is exactly where L1's sampling flips the result. Fix: in extraction, split "X and Y"
competencies into two, or store them as `any_of` groups, which `constraints.Problem` already supports.

### L4 (Low): the final round skips the held-for-review check
`pipeline.py:452` (`rnd < self.ts.max_rounds`): in round 3 an LLM-drafted team can win even when the reviewed optimum
scores higher. In run 3c784bb549d2 both drafts were Childs, so it didn't matter. In the last round, add the reviewed
optimum to the drafts (verified by code) and let `decide()` rank them by `p.quality`.

### L5 (High, upgraded): the retrieval rewrite is regenerated by the LLM each run
The rewritten query differed across the three Math Bio runs, but the pool happened to be identical. Statistics (PD-18-1269)
showed the real effect. Two wordings of the rewrite alternated, which swapped Datta and Lozano in the pool and changed the
evidence records of 2-4 candidates. The coverage cache then missed, and the team flipped between Gel + Hong and an abstention
on every other build.
**Implemented (2026-10-20):** `retrieval.rewrite_key()` hashes the rewrite prompt version, rewriter model and input (solicitation
text + staffed competencies). `Orchestrator._reusable_rewrite()` reuses the latest rewrite of the same solicitation version with
that key, logged as `run_log.rewrite_reused_from`. Statistics afterwards: Gel + Hong on 3 of 3 builds.

### L7 (Medium): a support-judge outage at validation failed the whole build
With GLM returning 502, the critic and the evidence review degraded as designed, but `validate()` raised and the build ended as
`failed` (8 of 8 builds on 2026-10-20 13:00). **Implemented:** the validation stage catches the failure, sets the LLM-written
text aside and uses the template justification (verbatim spans) checked by code, then marks the build degraded.

### L6 (Design, not a bug): one-person teams
Minimizing team size gives one-person teams for Math Bio and Plasma (accepted in #20). That is why the structure differs
from the portal's. A `min_team_size` (e.g. 2-3) setting with the same lexicographic objective would stay deterministic and
overlap more with the portal.

## 4. Inconsistencies seen in the portal (if you can change it)

- **P1: the drafted prompt changes every run.** The "Original" research-need text for Math Bio was reworded between runs 1 and 2, and the
  "Optimized" term expansion (thousands of characters) also changed. Everything downstream gets a different query. Fix: cache the
  drafted and optimized prompt per opportunity number and version, or generate both at temperature 0 with a fixed seed.
- **P2: the lead is chosen from a minority draft.** In run 2, Childs was made lead from 1 of 3 drafts, while Jing Chen and
  Kraikivski were in 3 of 3. Fix: choose the lead deterministically (most "lead" votes, then most member votes, then h-index, then name).
- **P3: members with a single vote get in on the aggregator's say-so.** Liu/Deng (run 1) and Cheng/Childs (run 2) were included from 1 of 3
  drafts "for complementary expertise". Fix: require 2 of 3 votes, and use one explicit, logged rule for any exception.
- **P4: the final call can return no text.** PAR-25-112 attempt 1 failed with `No text in response (stop_reason='max_tokens',
  blocks=['thinking'])`. This is the same failure as local #9. Fix: lower the reasoning effort or raise max_tokens for the aggregator,
  and retry once with thinking off.
- Speed: 6-10 minutes per portal build, against 1-4 minutes local.

## 5. Round 2 (2026-10-20 afternoon): four more grants

| Grant | Local (repeat builds) | Portal | Match |
|---|---|---|---|
| PD-22-1267 Topology | **Gel** (2/2) | **Gel** (lead) + 9 (Mihalcea, Sharpe, Dua, Shimozono, Herr, ...) | lead matches |
| PD-18-1269 Statistics | **Gel** (PI) + Hong (3/3 after the L5 fix) | **Gel** (lead), Higdon, Gramacy, Deng, Johnson, Ferreira, Borggaard, Spanos (Hong was the alternative lead in 1 of 3 drafts) | lead matches |
| 22-624 Astronomy & Astrophysics | **Vogelaar** (2/2) | **Arav** (lead), Lucero, Simonetti, Higdon, Shoemaker, Crawford, Mariani | **no overlap** |
| 25-537 NSF-DFG Chemistry | **Matson** (2/2) | failed (`max_tokens`) | n/a |
| 26-519 MPS Chemistry | Gentry (2/2) | not on the portal (its grant list was synced 2026-05-20) | n/a |

Every local build in round 2 was repeatable once L5 was fixed.

### L8 (quality): Astronomy picks a particle physicist over an astronomer
The five AAG research areas are, correctly, an any-of group, so a one-person team needs one area. Vogelaar (score 790) wins on
"astronomical instrumentation" with a liquid-argon dark-matter detector paper. Arav, the portal's lead (quasar outflows, 144 publications),
was not in the 20-person pool: the pool is filled round-robin over 8 queries and reaches 20 at about depth 5, while Arav ranked 6th and 9th.
The extragalactic query ranked string theorists and particle physicists above him. Even in the pool he would lose 768 to 790,
because `Problem.quality` ranks equal-size teams by metric score only and ignores how central the evidence is.
Possible fixes (not implemented):
1. Raise `pool_size` for many-query solicitations, or fill the pool by fused RRF score instead of strict round-robin depth.
2. Add the coverage rubric level to the second objective, e.g. score + w * sum(level of covered competencies), so a level-3 core match
   beats a level-2 borderline one. It stays deterministic.
3. Give "astronomical instrumentation"-type tool competencies less weight than the research areas when they share an any-of group.

**Implemented (2026-10-22): fix 2.**
- The second objective is now `Problem.value` = metric score + evidence, where evidence = `VTGRANTS_EVIDENCE_WEIGHT`
  (default 50) × the sum of rubric levels of the member's covered competencies.
- CP-SAT, the brute-force solver, `Problem.quality` and the greedy drafter all use it. It is recomputed when critique
  withdraws evidence, and logged in `optimizer_input.evidence`. The chat explains it ("score S + evidence E = V").
- Weight 0 restores the old metrics-only ranking.
- Tests: `test_evidence_objective.py` (3 tests).

Testing also exposed problems in the support-judge prompt, fixed in support-v4 and v5:
- v4: a shared qualifier applies to each part. This fixed Mariani's particle detector counting as "astronomical
  instrumentation".
- v5: dropped the "two fields wanted together must both be shown" exception. The judge applied it to alternatives such
  as "AAC and signed languages" and "NLP and automation of measurement".

Every prompt version re-judges borderline spans once. After that the support cache keeps them fixed, so teams repeat
within a version but can move when the prompt changes.

Final state (support-v5 plus the evidence objective), each grant built at least twice through `python app.py`:

| Grant | Team | Builds | Before these changes |
|---|---|---|---|
| Astronomy 22-624 | Lucero | 766576c3af4a, e18247dac669 (also 0bba5843b5ee, c8bc1f5a050c) | Vogelaar |
| Statistics PD-18-1269 | Hong + Franck | a077d64b648c, 3bd83a7e10bf | Gel + Hong |
| Topology PD-22-1267 | Gel | 90d66f1286df, 2991b51ff316 | Gel |
| Plasma PD-23-1242 | Farcas | 58c9f59c22ec, 5ccdbc8b2016 | Farcas |
| MPS Chemistry 26-519 | Moore | 3886457caafa, 79c6f96bddad | Gentry |
| NSF-DFG Chemistry 25-537 | Matson | ad9052a1c2dd, b43a1a1aaa1a | Matson |
| PAR-25-112 (multimodal dropped) | abstains | e5ec49191bb7, 4181e661d152 | Bell + Scarpa-Friedman + Calderwood + LaBarrie |

Notes on the table:
- Astronomy: Lucero's spans are galaxies in the cosmic web, H I observations of M83, and a radio-telescope transient
  instrument. She beats Shoemaker (745) at 744 + 400 evidence.
- MPS Chemistry: Moore has verified evidence in 8 chemistry areas, Gentry in 6. Moore's evidence bonus outweighs
  Gentry's 300-point metric lead.
- PAR-25-112: v5 rejects Bell's span ("studies expressive language outcomes and parenting/temperament predictors, not
  measurement of the language environment"). That is defensible. It also rejects LaBarrie's span ("inclusive parenting
  measures and measurement bias by race/ethnicity, not culturally and linguistically responsive assessment"), which is
  borderline.
- Remaining weakness: a single judge call decides each borderline span. Fix (not implemented): take a majority of 3
  support-judge votes the first time a span is judged, then cache that verdict.

**Implemented (2026-10-23): support votes.**
- A span's first support verdict is now the majority of `VTGRANTS_SUPPORT_VOTES` (3) judge calls, run concurrently.
- Each vote uses seed + k. The first runs at the LLM temperature, the others at `VTGRANTS_SUPPORT_VOTE_TEMPERATURE`
  (0.5). The reason records the tally, e.g. "(3 of 3 votes)".
- Only a majority of the configured votes is cached. A failed vote is skipped; a split caused by a failure is not
  support and is re-judged next build. If every vote fails, the call raises as before.
- The cache's judge id carries the vote count (`:v3`).
- Tests: `test_support_votes.py` (4 tests).

### L9 (High): query embeddings from ARC are not deterministic
- Embedding the same text 4 times through `arc:Qwen3-Embedding-4B` gave vectors that differ by up to 1.1e-3 per
  component.
- Only the solicitation's own vector was stored. Competency and topic queries were embedded live each build.
- The noise reordered near-tied records in `retrieve()`'s per-query evidence picks. That changed a candidate's
  evidence set, and so its coverage-cache key and its coverage.
- Seen on Statistics: between 10-22 and 10-23 Hong's evidence swapped one record. Hong lost statistical theory
  (rubric level 1 on the new set) and stochastic modeling (the judge misquoted "we review…" for "review…", which the
  verbatim check correctly rejected). The team became Spanos + Franck.

**Fix:** `embed.embed_text_cached` stores the first vector for each exact query text, as `embedding` rows with
item_type 'query' keyed by the text hash. `retrieve()` and the `embed_query` fallback use it. Rows for a model are
cleared when the corpus-fitted LSA model is refit. Tests: `test_query_embedding_cache.py` (2 tests).

**Verified:** 7 grants × 2 passes through `python app.py`, with 232 query vectors cached. For every grant the
candidate pool, every candidate's evidence records and the team were identical across passes.

| Grant | Team (votes + query cache) | Builds |
|---|---|---|
| Astronomy 22-624 | Lucero | 3602eef1676d, 083f01430037 |
| Statistics PD-18-1269 | Spanos + Franck | 3c2df7d56204, f3998de3ac8c |
| Topology PD-22-1267 | Gel | e78616d1132c, fb8e7966a428 |
| Plasma PD-23-1242 | Farcas | 28ee9fd462d5, 2a5512572594 |
| MPS Chemistry 26-519 | Moore | 884d52835f91, cac0aee3b84a |
| NSF-DFG Chemistry 25-537 | Liu | aee247888e74, 8589a2f22184 |
| PAR-25-112 (multimodal dropped) | abstains: language environment measurement | 6d5958c2dea6, 05ed2f4a2971 |

Caveat:
- The cached vectors fix *which* near-tie wins, not whether the winner is the better record. Hong's theory paper
  ("we introduce this distribution … derive its theoretical properties") is no longer among Hong's 8 evidence
  records, so the Statistics team stays Spanos + Franck.
- Possible follow-ups:
  - Raise `VTGRANTS_EVIDENCE_PER_CANDIDATE` so near-ties at the cut matter less.
  - Repair a coverage span that matches the record text after whitespace or a dropped leading word, by storing the
    record's real text. Provenance is kept because the stored span is the source text.

### Portal issues seen in round 2
- **P4 recurs:** the `max_tokens` failure (all output spent on reasoning) hit 3 of 9 portal attempts (PAR-25-112, Topology, NSF-DFG Chemistry).
- **P5, session resets:** twice the portal's chat cleared itself mid-build after about 5 minutes (Topology, Statistics), and the result was lost.
- **P6, stale grant list:** the portal's grants.gov sync is from 2026-05-20, so newer solicitations (e.g. 26-519 MPS Chemistry) are missing.

## 5b. Post-build chat (2026-10-21), Statistics build a11ef188e9d2 (Gel + Hong)
Tested in the Streamlit chat box. Code: `src/vtgrants/teams/chat.py` and `POST /builds/{id}/chat` in `api.py`.

| Message | What happened | Verdict |
|---|---|---|
| "Can you explain your reasoning in more detail? Why these two people?" | Good answer: per-member competency coverage with claim citations, the leader rule (2 vs. 1 PI awards), and the weak c2 evidence from the dissent record. Says the record has "no fuller rationale" for why only two. | OK, but shallow |
| "Can you go deeper on that? Who else was considered…?" | Treated as a new question about the leader. Said "No other candidates … appear anywhere in the run record." The run log has a 20-person pool. | **C1, C2** |
| "Why wasn't Schabenberger picked instead of Hong?" | "The run record does not contain any information about a person named Schabenberger." He is in the pool and covers exactly Hong's c1, c2, c5, c6. | **C2** |
| "Can you leave out Hong and build the team without them?" | Not recognised as a change. The LLM refused: "the record contains no alternate candidate." That is false. | **C3, C2** |
| "Remove Hong" | Revision build f21ac4e03918: Gel pinned, Hong excluded. Result: Gel + Schabenberger, complete in 73 s. | Works |
| "Make a new team for this grant with completely different people." | No intent for this. The LLM declined: "no candidate pool … any replacement team would have to be invented." | **C4** |

Parser check (`parse_revision`, offline). Recognised: remove / drop / exclude / "Can you remove X?" / "Remove X and Y" /
replace / swap X for Y / add X. **Not recognised** (falls through to Q&A): "leave out X", "build it without X", "get rid of X",
"swap out X", "X should not be on the team", "Could you add X?", "make a new team", "start over". "Remove the co-PI"
and "Remove her" match the verb but resolve nobody, and they fall through silently.

### C1 (Medium): the chat has no conversation memory
`answer()` receives only the current message, never `b["chat"]`. So "go deeper on that" has no "that", and pronouns
("remove her", "the second one") can't resolve. Fix: pass the last few turns to the chat model, and resolve pronouns and
roles ("the co-PI", "the leader") against the team before parsing a revision.

### C2 (High): the LLM answer discards the deterministic facts it should be built on
`deterministic_answer()` already knows the pool, the exclusions and each candidate's verified coverage
("X was in the candidate pool with verified evidence for …"). But when the LLM is available, `answer()` sends it only
team, leader, competencies, claims and dissent, and throws the deterministic text away. The model then truthfully says that
Schabenberger "is not in the record", and it falsely says that no alternate exists. Fix: add the retrieval pool to the chat
record (names, verified coverage, and why each lost: coverage, size or score, from `optimizer_input`), plus competency names,
and pass the deterministic answer as grounding. When a named person is in the pool but off the team, return the deterministic
answer directly.

### C3 (Medium): narrow revision grammar
Extend `REMOVE_RE` with leave out / without / get rid of / swap out / "shouldn't be on". Accept polite questions for add
("could you add X?") while still rejecting "why not add X?". When a verb matches but no person resolves, reply
"I couldn't tell who you mean; the team is A (role), B (role)" instead of sending it to the Q&A model.

### C4 (Medium): no "new team" / "different people" intent
Add an intent that starts a revision with every current member excluded and nobody pinned, i.e.
`orch.revise(id, add=[], remove=team_ids)`; the revise path already supports this (the pool has 18 other candidates). A plain
"rebuild" / "start over" should start a fresh build, which the near-determinism fixes now make reproducible.

### C5 (Low, UI): a revision from the Archived tab gives no feedback there
After "Remove Hong" in Archived teams, the page reloaded with the selection cleared and no message. The confirmation
(flash) and the new build only appear if you click over to Build team. Fix: switch tabs, or show the flash in the tab where
the request was made.

### Implemented (2026-10-22): C1 to C5
- `chat.py` (chat-v2):
  - `resolve_refs` resolves names, plus "the leader" / "the PI" / "the co-PI" and, when nobody is named,
    him / her / them / this person (taken from the latest turn that names exactly one person).
  - `parse_revision` handles more phrasings: leave out, without, get rid of, swap out, "shouldn't be on the team",
    and "could you add X?". A why / what question is never treated as a change.
  - "new / different / another team" (optionally "… but keep X") removes every current member.
  - When the verb matches but nobody resolves, it replies "I couldn't tell who you mean" and lists the team.
  - "Why not X?" for someone off the team returns the deterministic optimizer answer (coverage, X's score next to
    the members' scores, and the fewest-members-then-score rule) without calling the model.
  - "Who else was considered?" lists the strongest pool candidates.
  - The chat model's record now includes `other_candidates`, and the last 6 turns go to it as untrusted context.
- `api.py`: passes the thread (parent build's chat plus this build's) into `answer()`. The reply says who is held
  fixed, or "Building a new team without … ; no current member kept".
- `app/streamlit_app.py`: a change requested from Archived teams now shows its confirmation in that tab too.
- Tests: `test_chat_revisions.py` (7 tests). Live re-check on a11ef188e9d2:
  - "Why wasn't Schabenberger picked instead of Hong?" now answers from the pool (score 15 vs. Hong 724).
  - "Remove him" after "Tell me about Hong" removes Hong.
  - "Remove Hongg" asks who.
  - "Make a new team …" created c1d2d89aaa73 with nobody pinned and both members excluded.
- Live with the LLM (VPN back, 2026-10-22):
  - "Explain your reasoning in more detail" now walks through the rule (fewest members, then score) and why each
    member was picked, with claim citations and the dissent caveats.
  - "Who else was considered?" lists all 17 pool candidates with coverage and scores, the 1 with no evidence, and
    the exclusions (postdocs; Carey over the active-award ceiling).
  - "Why is Hong's stochastic modeling evidence weak?" is answered from the dissent record.
  - Two fixes in chat-v3:
    - The model called Hong "she". The prompt now says to use names and never guess pronouns.
    - The number guard blocked an answer that quoted the team total (1377). The total is now in the record.
- Revision builds:
  - "Leave out Hong…" gave build 6a6093f3c945: Gel + Schabenberger. That is the same team as the earlier
    "Remove Hong" build f21ac4e03918, so revisions are repeatable.
  - "Make a new team … completely different people" gave build d9b19b208a78. It abstained: "after critique, no
    candidate keeps verified evidence for: data collection, analysis, and interpretation". With Gel out, the
    pre-review withdrew most other evidence for that competency on cached support verdicts, e.g. "only mentions
    autocorrelation measures in data analysis; it does not show data collection or interpretation". The 5 remaining
    holders were withdrawn in critique. The chat side worked; the abstention is the compound-competency strictness
    from L3 (a span must show all three of collection, analysis and interpretation). Splitting compound competencies
    or judging them any-of would likely let this build staff.
  - Possible follow-up: when a new-team request abstains, say which current member to keep, e.g. "keep Gel"
    (supported).
- Done: the chat record no longer lists every exclusion (about 90 postdocs) one by one. See "Chat record size" below.

### L3 follow-up (2026-10-22): compound competencies, judged as one area
Splitting "X and Y" names in code was rejected. Most compound names in the builds so far describe a single field:
"extragalactic astronomy and cosmology", "homology and cohomology theories", "chemical structure and dynamics",
"Culturally and linguistically responsive research". Splitting those would create bogus competencies and change
teams that are already stable.

Instead, the support judge prompt (`review.py`, now `support-v3`) has a second scope rule:
- When a claim names one area as a list of its activities or subfields (e.g. "data collection, analysis, and
  interpretation"), the team covers it jointly. A span passes if it shows substantive work in at least one listed part.
- This does not apply when the name joins two distinct fields that are wanted together (e.g. "computational plasma
  physics and AI/ML methods"). Then the span must show both.
- The version bump means every span is judged once more under the new rule. After that, the support cache makes the
  result repeatable again.

Live results:
- "Make a new team … completely different people" on Statistics (a11ef188e9d2) now gives build 527f0f6ae13e:
  Gramacy (PI) + Datta. It abstained under support-v2.
- Datta's evidence for the compound area is "We use the method to detect rare mutational hotspots in exome
  sequencing data and to identify North American cities most impacted by terrorism". That is applied data analysis,
  and support-v2 had rejected exactly this span. It is borderline but acceptable under the any-part rule.
- Repeat builds under support-v3:
  - Plasma PD-23-1242: c3374e1084cf and 16d764db150c both give Farcas. That is unchanged. The two-field rule
    keeps "plasma physics and AI/ML" strict.
  - Statistics PD-18-1269: 8d3425d7319f and 27ac300ab8f7 both give **Deng + Hong**. That is stable, but it is
    no longer Gel + Hong. Deng's span "an unsupervised data filtering method to reduce manufacturing big data sets"
    now counts for the compound data area (support-v2 rejected it). Deng + Hong then wins on score, 1391 vs. 1377.
    Deng leads on prior PI awards (2 vs. 1).
  - The portal's Statistics lead was Gel. That match is lost. Hong is still shared with the portal team.
- support-v3 regression found while testing `python app.py` (2026-10-22):
  - Astronomy 22-624 gave Mariani (particle physics) twice: 060a53f781a6 and 9673a08267a6.
  - The cause was his span "developing RF-based trigger and tracking … a cryogenic micro-calorimeter". The judge
    accepted it for "astronomical instrumentation and tools" by dropping the qualifier "astronomical".
  - Fix, **support-v4**: a qualifier shared by the parts applies to each part. Instrumentation must be for astronomy;
    data work must be on data.
- Under support-v4:
  - Astronomy b257ea0ec203 and 0e1f4975d9ec both give Shoemaker (Physics). His spans are a dark-matter cosmology
    paper and constraints from the Milky Way's galactic magnetic fields.
  - Statistics b782ff77f346 and caf55498aabf both give Deng + Hong.
  - Topology 031dc5c87b6b (built through the UI) gives Gel. MPS Chemistry 5fd18766cd45 gives Gentry. Both
    are unchanged.
- Still L8: Lucero, an astronomer covering 3 of the areas, loses to Shoemaker by one score point (744 vs. 745),
  because equal-size teams are ranked by metric score only. L8 fix 2 (add the evidence level to the objective)
  would address this.

### Chat record size
`_pool_record` used to repeat a ~400-character explanation for every pool candidate and list each exclusion
separately: 21 kB for Statistics. Now:
- the selection rule appears once, plus `team_scores` (members and total);
- each candidate is `{name, verified_coverage, score, not_selected_because}`, where the reason is
  "selection_rule" or "no verified evidence";
- exclusions are grouped by reason, each with a count and 5 example names.

The block is now 3.2 kB. "Why not <excluded person>?" still gets the full reason, because that question goes to
`deterministic_answer`, which reads the complete exclusion list.

## 6. Raw records
Local build ids: Math Bio 3c784bb549d2, ab93dfb47e29, a902a486c81b (plus ca877d902e20, 2147bcb596b8, abstained: deadline);
Plasma 8873dc91f572, fc2291152d8c; PAR-25-112 9ed5f59b642a, a42cbb6242fe (dropped "multimodal communication measurement",
which no candidate covers; with it, 046c7aead20e and a379abf7ff97 abstained identically).
