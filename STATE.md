# STATE
Updated: 2026-12-08

## Phase
framing done; E01 (Stage 1 OLL) planned, not implemented. Onboarding complete.

## Current question / hypothesis
Does prequential-code-length attribution (OLL) beat always-same-repair and in-sample selection? Gates G0-G5 in experiments/E01/spec.md.

## Latest evidence (one line each: run_id or artifact -> finding)
- none yet; pilot reference code now in pilots_2026-12-07/ (env.py, release2.py; imports audit/wmedit absent)

## Next action
- Task (old): batch 1 delegated (brief: experiments/E01/brief_impl1.md): world/render/encoder/ledger/lens/library + T2,T3,T4,T6,T7. Batch 2: audit, arbitrate, planner, evaluate, streams, metrics, run, baselines, T1,T5,T8.
- Decision it informs: whether G0 engineering passes so main grid can run.
- Read first: experiments/E01/spec.md (sec 5, 9, 11), AGENTS.md
- Done when: pytest passes T2-T8, `run.py --smoke` works, review APPROVE.
- Stop / ask user if: any spec DECISION POINT (T7 failure); pilot code release2.py/env.py unavailable.

## Blockers / open questions
- 2026-12-09 after bug fix (w(u) un-detached etc., see RESEARCH): G0: T2 PASS (0.0464 vs 0.0493), T3b,T3c,T4,T6' (0.988),T7 PASS; T3a FAIL (detJ 0.654 not in [0.8,1.25]; MSE ratio 1.09x vs 1.05; spec property of 256-transition buffer, 1.046x at 2048).
- T9 (dev seeds 0-2) winners vs GT: C4 HL,HL,HL PASS; C5 (HL) HP x3 FAIL; C7 (HLP) HP x3 FAIL; C12 (HP) HLP x3 FAIL; C1 (HP, report) HLP x3; C2 (HP, report) HL,HP,HL. Gate 1/4. V7 not run (leakage small, HP-H0 unchanged +3..+8 nats). No NaN. Results a08_oll/results/t9.md (old: t9_v1.1a.*).
- Reading: rank-8 affine lens fixes lighting (C4) but not chanperm (C5); HP/growth explains C5/C7 appearance cheaper than lens; lens (bias/rank) absorbs part of local push (C12) so HLP beats HP. Labels may need revisiting (identifiability), not just lens capacity.
- DECISION POINT: batch 2 blocked. Options: A5/A6 capacity diagnostic on dev seeds; revise GT labels/G1 for C5,C7,C12; park.
- 2026-12-09 A5/A6 diagnostic (dev seeds, results/t9_a5_r{2,32,64}.*, t9_a6.*): gate passes (C4,C5,C7,C12): r2 2/3,0,0,0; r32 3/3,1/3,0,0; r64 3/3,0,0,0; A6 NOT RUNNABLE (fixed-point inverse non-contractive, resid 0.70). No capacity makes C5/C7/C12 pass. HP wins C5/C7 at every rank (mixed NLL -84..-92); HLP < HP on C7 despite HLP containing HP (fit-order weakness?). Higher rank: C1 HL leak +6 -> +76 nats; C12 shifts HLP->HL. Conclusion: structural (hypothesis set / label identifiability), not capacity.
- Decision options now: revise GT labels/G1 (C5,C7,C12 identifiability), fix HLP fit order, or park E01.
- 2026-12-09 HLP probe (results/t9_hlp_probe.md, t9_hlpsuper.*): HLP train NLL worse than HP in 8/9 (C5,C7,C12 x3 seeds), BUT held-out: HLP beats HP on C12 (-92..-102 vs -79..-92) and HP overfits (train -145 vs held-out -81); HP beats HLP on C7 held-out (-82..-93 vs -76..-78). hlp_superset (min train NLL) does NOT help: winners C5 HP, C7 HP, C12 HL; gate 1/4. Do NOT adopt it (in-sample selection, flag stays off). HLP lens detJ up to 18.9 (C7 s2): lens still expands.
- Next decision: user chooses spec v1.2 label/G1 revision vs park. Batch 2 blocked.
- 2026-12-10 spec v1.2 W3 gate on dev 0-2 and dev-B 3-5: PASS C4 (HL 6/6), C5 (HP 5, HLP 1), C7 (HP 6), C12 (HLP 6). C1 HLP 6/6, C2 HL 5/HP 1 (report-only). Thin margins: C5 0.42-5.9 nats, C2 0.14-6.1, C12 min 2.3. Files: results/t9_devB.*, t9_gate_v12.md.
- OPEN DECISION (W5): T3a stays failing (detJ 0.654, MSE 1.09x). Accept as known G0 failure or amend T3a. Then batch 2 (audit, arbitrate, planner, evaluate, streams, metrics, run, baselines, T1,T5,T8) can start; calibrate h on dev seeds 0-2 only.

