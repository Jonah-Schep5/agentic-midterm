# Evaluation

Run date: 2026-09-23. Data: 501-person College of Science roster, 21,485 Scopus works, 1,561 NSF
and 585 NIH awards to VT (2012–2026), and 902 open Grants.gov opportunities that list VT as
eligible. Models: `BAAI/bge-small-en-v1.5` (dense) blended 0.7/0.3 with `lsa-256` (TF-IDF + SVD).

**The rankings below use the heuristic rerank** (similarity order plus an extractive rationale);
they were measured before the LLM rerank moved to ARC. The LLM rerank now runs on the ARC model
(`vt-arc-llm`), and dropping invented citations is covered by unit tests. A live top-20 run on
grantsgov:278447 (NSF Computational Mathematics) took ~50 s, put the mathematicians at fit 72–90
and scored the adjacent computational chemists 30–45, and dropped no citations. Re-run the
spot-check with ARC configured before trusting LLM fit scores.

## 1. Entity resolution

| outcome | PI/co-PI records |
|---|---|
| auto-linked (confidence ≥ 0.85, no rival ≥ 0.5) | 585 (100 of them ORCID-confirmed by grant number) |
| review queue | 7 award links + 10 split OpenAlex author profiles |
| no roster candidate | 3,027 (mostly PIs from other VT colleges) |

- 205 of 501 faculty end up with at least one linked NSF/NIH award.
- **Audit:** 25 randomly sampled auto-links were all consistent on name, department, NSF division /
  NIH institute, and topic. This checks plausibility; it is not independent verification.
- Items left in review are the intended hard cases: a same-name "Wei Liu" with a University of
  Cincinnati email, NIH awards that start more than a year before the matched person's VT hire date,
  and full-name matches with no topical overlap.

**Bugs found and fixed during evaluation**

- Initials-only Scopus variants ("Das, S.") linked Sanmay Das (CS) to Subrata Das (Physics). They
  can no longer override a conflicting full first name.
- Full-name variants from the person's own Scopus profile still bridge real alternate names:
  Scott/Scotland Leman, Mihaela "Stanca" Ciupe, Cristina/Tina Dura.
- A bug skipped the hire-date, department, and topic checks for every full-name match. Fixed, and
  covered by `tests/test_resolve.py`.

## 2. Backtest (held-out awards)

For every NSF/NIH award from 2016 on whose PI resolved to a roster member:

- the award is removed from the PI's profile;
- only evidence dated **before** the award start is used;
- faculty hired more than 1 year after the start are left out of the pool (median pool 264–271
  people).

We record the true PI's rank.

- **abstract mode** queries with the award's own abstract. This is an upper bound, because the PI
  wrote the text.
- **program mode** queries with the centroid of the *other* VT awards in the same NSF program / NIH
  institute + activity code. This is the closer proxy for "solicitation → PI".

Weights were tuned on the `tune` half (md5 of the award ID). The final numbers are on the untouched
`test` half:

| test split | n | recall@5 | recall@10 | recall@20 | MRR | median rank |
|---|---|---|---|---|---|---|
| abstract, hybrid (shipped) | 145 | 0.945 | 0.972 | 0.993 | 0.83 | 1 |
| abstract, dense only | 145 | 0.903 | 0.959 | 0.986 | 0.79 | 1 |
| **program, hybrid (shipped)** | 92 | **0.533** | **0.630** | **0.739** | 0.36 | 5 |
| program, dense only | 92 | 0.500 | 0.641 | 0.750 | 0.38 | 5 |
| random baseline | – | 0.019 | 0.038 | 0.076 | – | – |
| abstract, **Qwen3-Embedding-4B** hybrid (2026-10-07) | 145 | 0.959 | 0.986 | 0.993 | 0.85 | 1 |
| **program, Qwen3-Embedding-4B hybrid** (2026-10-07) | 92 | **0.543** | **0.652** | **0.793** | 0.37 | 5 |

The Qwen rows replace `bge-small` with `arc:Qwen3-Embedding-4B` (served by ARC, 2560-d, Qwen
query instruction on the solicitation side) and keep the 0.7 / 0.3 blend with `lsa-256`
(`data/eval_test_qwen_hybrid.json`). Qwen is ahead in every column. The gain is largest at
recall@20 in program mode (0.739 → 0.793). At n = 92 that is about 5 more awards whose PI is
found, so treat it as an improvement within noise rather than a settled one. The blend weights
were tuned with bge on the `tune` half and were not re-tuned for Qwen.

All sampled awards, hybrid (n = 312 abstract / 196 program; `data/eval_all_hybrid.json`):

| mode | recall@5 | recall@10 | recall@20 | by source (recall@10) |
|---|---|---|---|---|
| abstract | 0.894 | 0.933 | 0.965 | NSF 0.92, NIH 0.97 |
| program | 0.490 | 0.607 | 0.719 | NSF 0.67, NIH 0.44 |

**Reading the numbers**

- The realistic task (program mode) puts the eventual PI in the top 10 about 60% of the time, from
  a pool of ~270. That's 16× random. It works as a shortlist, not a final answer.
- NIH program mode is weak (0.44). An NIH "program" (institute + activity code, e.g. NIGMS R35) is
  far broader than an NSF program, so the centroid is diffuse.
- Scoring weights barely matter. A 90-point sweep over profile/item mix, top-k, award weight, and
  recency τ moved program recall@10 only between 0.51 and 0.59 on the tune half, which is within
  noise at n≈104. The defaults were kept.
- On the backtest the hybrid and dense-only versions tie. The lexical channel was kept for its clear
  gains on real solicitation text (§3), which the backtest can't measure because its queries are
  award abstracts, not solicitations.
- **Caveats:**
  - Program centroids can include awards that started after the held-out one (program text is
    treated as stable over time).
  - Co-PIs aren't counted as hits.
  - The pool includes only people with prior evidence in the database.

## 3. Spot-check: 10 real open solicitations (+1 exclusion case)

Outputs are in `data/spotcheck/*.txt` and `data/matches/*.csv`. "Targets" are faculty whose linked
awards and papers make them obvious candidates. Their ranks were checked before and after each fix.

| # | Solicitation | Top 5 (after fixes) | Verdict |
|---|---|---|---|
| 1 | NSF Computational Mathematics (PD-16-1271) | Miedlar, Embree, **Norton**, Deng, Crawford; then Rudi, Gugercin, Valeyev, de Sturler | **Mixed.** Numerical-linear-algebra / model-reduction faculty fill 5 of the top 9. Norton (math cognition) and two chemists are false positives. |
| 2 | NSF Mathematical Biology (PD-22-7334) | **Norton**, Childs, Kraikivski, **Van Mullekom**, J. Chen; Ciupe #7, Abaid #9 | **Mixed.** Childs and Ciupe (within-host / epidemic models) are right; Norton and Van Mullekom are not. Co-PIs suggested: Childs + L. Johnson (Stat), Childs + Hawley (Bio). |
| 3 | NSF Statistics (PD-18-1269) | **Van Mullekom, DeHart**, Hong, Deng, Hanlon | **Weak.** #1–2 rank on papers *about statistical collaboration practice*; research statisticians (Hong, Deng, Gel, Liu) follow. |
| 4 | NSF Structure & Physics of the Solid Earth (25-518) | Zhou, Stamps, Bodnar, King, Xiao | **Good.** Seismology, geodesy, and geodynamics faculty. Rolling deadline and text-only eligibility flagged. |
| 5 | NSF CAREER (22-586) | Hickman, Gulseven, Monarrez, Vargas-Muniz, Liu | **Filters correct, ranking meaningless.** 432 non-early-career people and 7 prior CAREER recipients (e.g. Figg 2025) are excluded with reasons. The call is topic-agnostic, and flagged as such; the useful output is the eligible list. |
| 6 | NSF MPS Chemistry Research Programs (26-519) | Crawford, A. Morris, Valeyev, Figg, Schulz | **Weak / umbrella.** All chemists, but biased toward computational chemists with software awards. Flagged as an umbrella call with a placeholder 2076 deadline. |
| 7 | NSF MPS Physics Research Programs (26-523) | Anderson, **Crawford (Chem)**, Pitt, Gray, Minic | **Weak / umbrella.** Physicists otherwise; a quantum-chemistry software award pulls in Crawford. |
| 8 | NIH BRAIN: Models & Methods for Complex Brain Data (RFA-DA-27-004) | Vijayan, van der Heijden, English, Bell, Howe; Meimei Liu #7 | **Good.** Systems neuroscientists plus a statistician whose work is graph auto-encoding of brain networks. That pairing is the call's intent. |
| 9 | AFOSR Young Investigator Program FY27 | Booth, Hickman, A. Gray, Rudi, Liu | **Filters correct, ranking weak.** Early-career filter applied; citizenship wording flagged. Topic-agnostic, same as CAREER. |
| 10 | NSF IUSE: EDU (23-510) | E. Johnson, Robertson Evia, Blackie, Stevens, Ball | **Good.** Education-genre call, so education evidence counts at full weight, and discipline-based education researchers lead. |
| + | NSF HBCU Excellence in Research (23-598) | none | **Correct.** All 501 excluded: "may only be submitted by accredited HBCUs". |

### Failure cases and what was done

1. **Education-genre leakage (fixed).** Before the genre signal, math-education researchers ranked
   #1–4 for Computational Mathematics, and the model-reduction / Krylov group sat at #13–57. Their
   texts say "mathematics" constantly; research mathematicians write about "interpolatory model
   reduction" and never use the word.
   - `genre.py` tags education/training items (terms, NSF EDU directorate, education venues; 3% of
     papers).
   - For research calls those items get 0.25 weight. For education calls (IUSE) they keep full
     weight.
   - Together with the lexical channel, this moved Gugercin from #13 to #7 and Embree from #14 to
     #2 (dense-only before → shipped hybrid after; per-step ranks in the spot-check log).
2. **Procedural text in solicitations (fixed).** Half of the Computational Mathematics synopsis is
   conference-submission rules, which pulled conference and symposium awards to the top.
   - Logistics paragraphs are now dropped before embedding.
   - Conference/workshop/travel/REU awards are down-weighted as evidence (0.3).
   - NSF's boilerplate sentence ("This award reflects NSF's statutory mission…") is stripped from
     908 award abstracts.
3. **"About the discipline" vs. "in the discipline" (open).** Norton (cognition/philosophy of
   mathematics) and Van Mullekom / DeHart (statistical-collaboration practice) still rank high for
   DMS calls. Their papers aren't education-genre, but they aren't research in the solicited area
   either. Similarity can't tell these apart. The LLM rerank, which reads the evidence, is the
   designed remedy; it is **untested here**. A heuristic user should read the "Closest evidence"
   line before acting.
4. **Umbrella and topic-agnostic calls (mitigated by flags).** "MPS Chemistry Research Programs",
   CAREER, and YIP have no specific research focus. Rankings then mostly reflect how much generic
   evidence a person has; faculty with many software/infrastructure awards (Crawford, Valeyev)
   surface everywhere. These calls are now flagged, and the right workflow is the eligible list plus
   the internal limited-submission / nomination process.
5. **Placeholder deadlines.** Grants.gov lists 2076 close dates for continuous-submission NSF
   programs. These are flagged, not treated as real dates.
6. **Limited submission is under-detected.** Only 4 of 902 opportunities were flagged, because
   Grants.gov synopses rarely state the limit. The full NSF solicitation or VT's internal
   limited-submission list is needed.
7. **Coverage.**
   - 26 faculty have no publication or award evidence and are logged as excluded for that reason.
   - Postdocs (92) are excluded by an **assumed** policy.
   - 296 faculty have no linked award, so their profiles are papers only.

## 4. Reproduce

```bash
uv run vtgrants evaluate --split test --max-awards 2000 --out data/eval_test_hybrid.json
VTGRANTS_LEXICAL_WEIGHT=0 uv run vtgrants evaluate --split test --max-awards 2000   # dense-only row
for g in 278447 341997 302271 357578 339594 363617 363621 359068 363829 344124 348599; do
  uv run vtgrants match --grant grantsgov:$g --top 10; done
```

## 5. Team builder (R33, R42)

Run date: 2026-10-07. Command: `vtgrants team evaluate --n 12 --runs 5 --stability-cases 3`
(report: `data/eval/team_eval.json`; every build is archived in `team_build` under `eval:*`).

**The LLM path was not exercised.** No ARC credentials were available, so every arm ran the
deterministic stand-ins: rules extractor, rules coverage judge, CP-SAT optimizer, greedy second
drafter, template writer, and no critic. The LLM path is covered only by tests with a scripted
two-family backend (`tests/test_teams.py`, `tests/test_planted_errors.py`). Because of this, the
R42 decision (`data/eval/deliberation_decision.json`) was **not written**. The orchestrator keeps
deliberation on until an evaluation with ARC models decides otherwise.

**Cases.**
- 12 held-out positives: NSF/NIH awards from 2016 on, `test` half only, with a PI and at least one
  co-PI resolved to roster faculty. The funded team is the answer. The award's title, program and
  abstract stand in for the solicitation. This is optimistic, because the PIs wrote that text.
- Leakage controls: the award is removed from the evidence, evidence is limited to records dated
  before the award start, and faculty hired after the start are excluded.
- 5 negatives that should abstain: three synthetic calls outside the College's work (naval sonar,
  fisheries stock assessment, asphalt pavement) and two real solicitations found by an "HBCU" search.

| arm | answered (pos.) | abstained (neg.) | funded-team recall | Jaccard vs. funded | funded members in pool | mean team size |
|---|---|---|---|---|---|---|
| optimizer only (deliberation off) | 0.42 | 0.40 | 0.26 | 0.22 | 0.93 | 2.2 |
| full (deliberation on, no LLM) | 0.42 | 0.40 | 0.26 | 0.22 | 0.93 | 2.2 |
| single agent, majority vote | not run (needs an LLM) | | | | | |

- **Stability (R29):** 3 cases × 5 runs gave pairwise Jaccard 1.0 and the same leader 5/5 times.
  The deterministic path meets R29 by construction. This needs re-measuring once sampling models
  are in the loop.
- **Flip rates:** none recorded. Without a critic, no round ever changed a draft.

**Reading the numbers**

- **Retrieval is not the bottleneck.** 93% of funded team members reach the 20-person candidate
  pool, which supports the per-competency, per-author-capped retrieval design.
- **Abstentions come from coverage, not from the optimizer.**
  - 7 of 12 positives abstain. In each case a single extracted competency had no verified
  evidence: "power grid" (twice), "quantum sensing", "methane emissions", "Mirror Symmetry",
  "dye-sensitized solar cells", and the Macdonald-polynomial terms.
  - Some are fair abstentions: the application domain is named in the award but never in the
    team's prior papers.
  - Others are misses by the lexical rules judge, which needs one sentence in one of a person's
    roughly 8 retrieved records to contain every word of the competency.
  - This is exactly the judgment the LLM coverage judge is designed to make.
- **The rules judge is not safe against out-of-domain calls.**
  - All three synthetic negatives got teams. Examples: "beamforming" and "sonar" matched
    signal-processing and bat-echolocation papers, and "rheology" matched mantle rheology.
  - A lexical judge cannot tell topical overlap from capability (Issue 3 in the design).
  - Until an LLM judge is configured, **treat no-LLM builds as shortlists for a human**. The UI
    and the dissent record already say "degraded" on every such build.
- **The negatives built from an "HBCU" search were the wrong test.**
  - Both were Army/Navy BAAs that mention HBCU/MI set-asides, not HBCU-only calls.
  - One abstained on an institution restriction in its text. The other abstained on an uncovered
    competency ("corrosion processes"), so it is not evidence about the eligibility gate.
  - A real HBCU-only call is covered by `test_abstains_on_uncovered_competency_and_ineligible_institution`.
- **Fixes made during this evaluation.**
  - Competency phrases may no longer span punctuation or line breaks, and phrases taken from
    broader-impacts or outreach sentences are dropped.
  - The rules judge matches inflections by common prefix rather than 5-letter truncation, so
    "transducer" no longer matches "transmission".
  - Together these moved funded-team recall from 0.17 to 0.26 and answered positives from
    0.33 to 0.42.
  - Coverage-cache keys now carry the judge version.

**To finish R42:**

1. Set the ARC variables in `.env`.
2. Re-run `vtgrants team evaluate` (the `single_agent_vote` arm then runs too).
3. Check `deliberation_decision.json`. The orchestrator follows it in `VTGRANTS_DELIBERATION=auto`
   mode and removes deliberation from the default path if it does not beat optimizer-only by more
   than run-to-run noise.
