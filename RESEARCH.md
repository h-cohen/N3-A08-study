# RESEARCH
<!-- Top: framing, changes rarely. Bottom: decisions log, append-only. -->

## Problem and motivation
A world model is wrong after a change either because the world looks different (lighting, colour, camera) or behaves differently (friction, blocked passage, reversed control). Methods that always apply one repair type, or pick by in-sample fit, misattribute (arXiv 2612.07580).


## Research question
Can a model attribute each surprise to perception or physics from prequential code length, and does the cheapest reversible edit then recover planning faster and without damage than always-same-repair baselines?


## Hypotheses
- H1 attribution correct (G1): >=90% pooled C1-C5, >=80% C7, >=80% C6, >=90% on C8/C9 reversions. Falsified below those.
- H2 recovery faster (G2): appearance/mixed (C4,C5,C7) median R <= 0.5x best baseline, CI of ratio <1; physics (C1-C3) <= 1.25x.
- H3 no damage (G3): C1,C2,C6 mean damage <=5%, CI upper <=8%.
- H4 recurrence (G4): C8,C9 R_rev <=32 transitions in >=90% of seeds.
- H5 ambiguity (report only): C10a/C10b same family (HL), recovery meets G2 criterion either way.
- H6 principled score needed (G5): B7 >=20 pts below OLL; ablations A1-A3 each lose >=10 pts.

<!-- H1, H2 ... each testable, with the result that would falsify it. -->

## Expected contribution (provisional)
Evidence-based perception-vs-physics attribution via prequential code length with change-of-variables term; persistent reversible library with exact recall; local physics edits. If G5 fails, contribution shrinks to "lens + A06 pages".


## Scope / non-goals
Stage 1 CPU toy only. Stage 2 (pretrained JEPA: LeWM/DINO-WM, PointMaze, PushT) needs research-lead go-ahead + N3-A06 Gate 2a. Out of scope: action lens, local lenses, encoder updates, sequential tests (spec sec 14).


## Data, compute and constraints
Synthetic 2D world + random-render frozen encoder (D=64). CPU torch, 1 thread/worker, ~150-250 CPU-h full grid. Spec: experiments/E01/spec.md.


## Evaluation protocol
Test seeds 10-19, paired bootstrap 10,000 resamples, mean + 95% CI. Dev seeds 0-2 only to calibrate CUSUM h. 100 eval episodes per region set per eval point. Recovery vs oracle refit (B10). Details spec sec 8-9.


## Risks / alternative explanations
Spec sec 13: rank-8 lens too weak (B9 vs HL, A5/A6); p_other=0 aliasing; growth cap; solve cost; prequential ties. Novelty risk: read Sandwich-Residuals and 2612.07580 in full before write-up.


## Key literature
arXiv 2609.21740 (Sandwich-Residuals); arXiv 2612.07580 (Detection Is Free, Diagnosis Is Not); arXiv 2611.23620; arXiv 2407.20651 (CSR). Not yet read in full by us.

<!-- Verified links/DOIs only. -->

## Decisions log
<!-- Durable decisions only, not a diary. Format:
YYYY-MM-DD | decision | alternatives rejected | evidence (run_ids/spec) | implication -->
2026-12-08 | adopt spec N3-A08 Stage 1 as E01, binding | none | experiments/E01/spec.md | implement per spec sec 11 order
2026-12-08 | code in a08_oll/ at repo root, results a08_oll/results/ (ops write access added) | spec path projects/N3_continual_world_models/a08_oll/ not applicable here | AGENTS.md Layout | experiments/results.jsonl points to runs.jsonl
2026-12-08 | spec v1.1 amendment adopted (raw-space likelihood, kernel-mass familiarity, T2/T3/T6 replaced, T9+C12 added, G1 narrowed to C4,C5,C12,C7) | v1.0 canonical-space objective with log-det (expansion/collapse: det J 611 no-shift, 0.0079 C1) | batch-1 G0 results; user sandbox repro | rerun G0 regressions then T9 before batch 2
2026-12-09 | fix implementation bug: lens fit must differentiate through w(u) in Sigma (was detached); stable log-kappa; centres from train codes only; lens init uses seeded generator | none (restores spec V1 as written) | review ses_da5655df1ffebZrn6pEbAFin9a, experiments/E01/brief_review2.md | rerun G0 regressions + T9 once on dev seeds
2026-12-09 | A5/A6 diagnostic: no lens capacity fixes T9 C5/C7/C12 (A6 not runnable); failures structural. User approved probing HLP fit order; if HLP < HP on training NLL, add flagged HLP variant "HLP-superset" (min training-buffer NLL over {pages under identity lens, pages under fitted lens}), rerun T9 once at r=8 | direct label revision, park | a08_oll/results/t9_a5_*, STATE | spec v1.2 draft pending user sign-off on any change to HLP
2026-12-10 | spec v1.2: accepted families C5,C7,C12 = {HP,HLP}, C4 = {HL}; T9 gate on dev 0-2 and dev-B 3-5; claim narrowed to "lens-invertible appearance vs changes needing local pages"; hlp_superset rejected | keep v1.1 labels; capacity/lens-reg changes | t9.md, t9_a5_*, t9_hlp_probe.md | post hoc on dev 0-2, validate on dev-B 3-5 before any test seed
2026-12-10 | spec v1.3 FROZEN for test seeds 10-19: T3a accepted as known G0 failure (detJ 0.654, MSE 1.09x); v1.2 accepted sets gate G1, strict v1.1 labels reported alongside (D3); D1 track detJ + held-out raw-MSE ratio per committed lens, C11 alarm family, HL/HLP commits on C1,C2,C12; D2 margins in nats/transition + transitions to Delta=10 (<0.01 nats/transition = "effectively tied"); D5 A10 trimmed-lens (C4,C7,C12, report-only); D6 B9,A5,A6 also on C5 | amend T3a, further label changes | experiments/E01/spec.md Amendment v1.3 | no label/criterion/threshold/default may change after first test-seed run; later changes = new version, post hoc
2026-12-10 | PRE-REGISTERED predictions (before any test seed): G1 v1.2 labels pass; G1 strict fails on C5,C7; G2 C4 pass (<=0.5x best baseline); G2 C5,C7 FAIL; G2 C1,C2,C3,C12 <=1.25x best; G3 C1,C2,C6 pass; G4 C8,C9 pass | - | spec D4 | deviations in either direction informative; do not change anything to meet them
