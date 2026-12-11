Objective: apply spec v1.1 Amendment (end of `experiments/E01/spec.md`; it overrides earlier sections) to the batch-1 code in `a08_oll/`, rerun G0 regressions, then run T9. Spec is binding; do not change any value.
Steps:
1. V1: lens/likelihood in raw code space (Woodbury inverse, Sigma=diag(sigma_d^2+(1-w(u))s_d^2), no log-det, lens fit = -mean log N + lam||theta||^2). V2: drop predictive-variance term; kappa = unnormalised kernel mass over 16 nearest active centres; kappa_min = 5th pct on held-out source; w(u)=sigmoid((log kappa - log kappa_min)/0.5); kappa also drives growth. Keep the v1.0 objective available behind a flag only for T3b/A1 negative control.
2. V6: add world dynamics context `patch_current` (inside P, after normal step add +0.10 to x, then clip) as condition C12.
3. Add `a08_oll/hypotheses.py`: fit functions for HL, HP (spec 5.8 HP steps 1-5; V7 selectivity behind a flag, off by default) and HLP, each recomputing from the source ledger and the whole buffer. No arbitration loop, alarm or baselines (batch 2).
4. Tests: rerun T2 (V3 criteria; map error as diagnostic), T3a,T3b,T3c (V4), T6' (V2: AUROC of -kappa, held-out source vs `lighting` codes >=0.95), T4, T7.
5. T9 (V5) as `a08_oll/t9_attribution.py`: conditions C1,C2,C4,C5,C7,C12 at p_other=0.3, dev seeds 0,1,2; fit HL,HP,HLP once on first 256 post-change transitions; score raw NLL (V1) on 2,000 fresh transitions with the same visitation mix; also report NLL separately on changed and unchanged regions. Write `a08_oll/results/t9.json` and `t9.md`.
6. If T9 fails on physics conditions (C12 gate; C1,C2 report-only) with large page leakage into unchanged regions: enable V7 once, rerun T9, report both tables. If still failing: STOP, DECISION POINT, report.
Allowed files: `a08_oll/**`, `pyproject.toml`, `uv.lock`. Not allowed: spec, memory files. Do NOT start batch 2. Spec ambiguity: stop and report.
Acceptance: pytest green for T2,T3a-c,T4,T6',T7 or failures reported with numbers; T9 full table in report (per condition x seed x {H0?,HL,HP,HLP}: NLL mixed / changed / unchanged), gate verdict per condition, which hypothesis wins.
Report <=40 lines (T9 table is the exception to the 20-line default).
