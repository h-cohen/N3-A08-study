# N3-A08 · Occam Lens–Ledger (OLL): attribute each world-model surprise to perception or physics, then make the cheapest reversible edit

> **Status (2026-12-08, v1.1).** Implementation-ready for Stage 1 (CPU toy). **Read Amendment v1.1 at the end first: it overrides §5.4–5.6, T2, T3, T6 and G1, and adds T9 and C12.** Stage 2 (pretrained JEPA world model) is conditional on Stage 1 gates and on N3-A06 Gate 2a. Nothing in this spec has been run yet except the N3-A06 pilot it builds on (`pilots_2026-12-07/`).
>
> **Audience.** An implementation agent with no prior context. Implement everything in Stage 1 exactly as written: components, baselines, conditions, metrics, tests and gates. Where the spec says **DECISION POINT**, stop and report rather than improvise. Interpretation of results belongs to the research lead; your job is a faithful, reproducible implementation plus the result tables defined in §9.

---

## 1. The idea in one paragraph

A world model can be wrong after a change for two different reasons: the world **looks** different (lighting, colour, camera), or it **behaves** differently (friction, a blocked passage, a reversed control). OLL keeps two kinds of knowledge separate:
- a **ledger**: a forgetting-free, closed-form dynamics model on local sparse features, from N3-A06;
- a **lens**: a small, invertible, global map from current encoder codes into the codes the ledger knows.

When the model is surprised, OLL treats each possible repair as a hypothesis:
- no edit;
- recall a stored past world version;
- refit the lens;
- release and refit local ledger pages;
- lens then pages.

It scores each hypothesis by its **prequential code length** on the post-change data. This is how well each hypothesis, fitted only on data seen so far, predicts the next block before seeing it, under a proper likelihood that includes the lens's change-of-variables term. OLL commits the shortest explanation. Every edit is stored, never overwritten, so a recurring world (lights back on, floor dries) is recalled in a few transitions.

## 2. Claim to test

When appearance and dynamics changes arrive in a continual stream, OLL should do three things:
1. **Attribute correctly.** Identify which kind of change occurred, against known ground truth.
2. **Recover planning faster.** For appearance changes, a global lens transfers to regions not yet revisited. For local physics changes, pages leave the rest intact.
3. **Damage nothing.** Unchanged knowledge stays exact.

It should do better on all three than any method that always applies the same kind of repair. That includes repairs selected by in-sample fit, which recent work shows can mislocate failures.

## 3. Novelty position (from a literature search on 2026-12-08)

About 20 targeted searches covered: observation-shift vs dynamics-shift attribution, world-model test-time adaptation, dynamics-anchored alignment, factored change models, fault isolation, online model selection, forgetting-free world models and continual reuse. The closest work and the differences:

| Prior work | What it does | What OLL adds |
|---|---|---|
| Sandwich-Residuals (arXiv 2609.21740) | Frozen JEPA world model. Input-side (visual, action) and output-side residuals updated **jointly** by prediction loss. No attribution. Residuals reset every episode. | Explicit, evidence-based attribution between perception and physics edits. Persistent, reversible library across a continual stream. Local physics edits. |
| Detection Is Free, Diagnosis Is Not (arXiv 2612.07580) | Shows that adapting one module at a time does not reliably locate a failure. Encoder-only adaptation recovered about half of full fine-tuning on a combined shape-and-dynamics shift. Diagnosis protocol only, no method. | A selection rule designed to be reliable: structurally distinct, capacity-limited edit families; prequential (out-of-sample) scoring; a proper change-of-variables likelihood. B7 reproduces the naive repair-based rule as a baseline. |
| How Uncertain Is My Action? (arXiv 2611.23620) | Frozen model. Identifies typed **action-input** transformations (rotation, gain, shear) with calibrated tests, within an episode. | Observation-side lens vs local dynamics pages; continual memory and recall. |
| ALRA (NeurIPS 2026) | Affine residual on the action embedding fixes actuation-type dynamics shifts. | Not about attribution; see Future derivatives (§14). |
| AdaJEPA, JEPA-TTT, OpTTA, few-shot residual adaptation | Test-time adaptation of the predictor and/or encoder by prediction loss. No attribution, no forgetting guarantee. | Baselines B5/B6. |
| AdaRL (ICLR 2022); CSR (arXiv 2407.20651) | Factored change parameters for observation, transition and reward, learned from multiple source domains, then estimated in a target domain (transfer, not a continual stream). | Online, single-source, continual. Local physics edits. Arbitration by prequential code length. Reversible library. No multi-domain pretraining. |
| Dynamics cycle-consistency (ICLR 2021, L130); N3-A02 | Learns observation/action correspondence across domains from unpaired transitions. | Uses the same anchor (shared dynamics) for one edit family only, and **decides** whether that family explains the change at all. |
| Losse / FTL Online Agent (L159, L160); N3-A06 | Forgetting-free sparse closed-form world model; A06 adds audit-triggered local release. | A06 is OLL's page edit. A06 alone misreads appearance changes as physics changes everywhere. |
| Classical fault detection and isolation | Separates sensor faults from process faults with structured residuals and likelihood-ratio tests, using known physical models. | Learned latent world model from pixels. Hypotheses are edit families with learned parameters. Continual library. Planning-level evaluation. |

**Claims the experiments must establish for the novelty to hold.**
- (a) Attribution is accurate (G1).
- (b) Attribution matters for planning (G2: beats the always-same-repair baselines).
- (c) The principled score is necessary (G5: beats in-sample, repair-based selection).

If (c) fails, the contribution shrinks to "lens + A06 pages", which is a weaker composition.

**Residual novelty risk.** Search cannot prove absence. Before any write-up, the research lead should read Sandwich-Residuals and Diagnosis-Is-Not-Free in full, and search for "prequential", "model selection" and "world model adaptation" in 2027 venues.

## 4. Notation

- True state s ∈ [−1,1]², action a ∈ [−1,1]².
- Observation o ∈ R^64. Frozen encoder code z = E(o) ∈ R^D, D = 64.
- Lens L_θ: R^D → R^D. Canonical code u = L_θ(z).
- Ledger predicts the canonical increment Δ̂(u,a).
- Appearance context c (rendering parameters). Dynamics context d (physics parameters).
- t indexes deployment transitions. t_c is the change time; t_r the reversion time.

## 5. System to implement (Stage 1)

### 5.1 World simulator (`world.py`)

- **Domain.** The square [−1,1]², with clipping at the walls.
- **Dynamics.** s′ = clip(s + g · R_d(s) · a_c + f(s) + ε, −1, 1), where:
  - a_c = clip(a, −1, 1) and g = 0.12;
  - ε ~ N(0, σ_s² I) with σ_s = 0.005 (ablation A9: 0.02);
  - f(s) = 0.06 · [sin 3y, cos 3x] in the default world;
  - f_sym(s) = 0.06 · [sin 3x, cos 3y] in the symmetric world, used only by C10.
- **Patch.** P = {x ∈ [−1, 0], y ∈ [0, 1]}. U = complement of P. U_far = points of U at distance > 0.15 from P.
- **Dynamics contexts d:**
  - `base`: R_d = I everywhere.
  - `patch_reverse`: R_d(s) = −I for s ∈ P.
  - `patch_friction`: R_d(s) = 0.4 · I for s ∈ P.
  - `global_gain`: R_d = 0.6 · I everywhere.
  - `xflip_action`: R_d = diag(−1, 1) everywhere. Symmetric world only.

  The context is evaluated at the pre-transition state s.
- **Requirements.** Vectorised over a batch in torch, with a deterministic `torch.Generator` passed explicitly.

### 5.2 Rendering and appearance contexts (`render.py`)

- **Base rendering.** o = tanh(W_r s + b_r), with W_r ∈ R^{64×2} ~ N(0, 2.5²) and b_r ∈ R^64 ~ N(0, 0.5²). Drawn once per seed from `render_seed = seed`.
- **Appearance contexts c:**
  - `base`: as above.
  - `lighting` (global): o = tanh(γ ⊙ (W_r s + b_r) + δ), with γ_i ~ U[0.7, 1.3] and δ_i ~ N(0, 0.3²), drawn once per seed.
  - `chanperm` (global): o = Π o_base, where Π permutes a random 30% of the 64 channels among themselves (a derangement within that subset).
  - `repaint` (local): o = tanh(W_r s + b_r + w(s) Δ_P), with Δ_P ~ N(0, 0.8²)^64 and w(s) = σ(dist_in(s, P)/0.05). Here dist_in is the signed distance, positive inside P.
  - `mirror` (global; symmetric world only): o = o_base(M s), with M = diag(−1, 1).
- **Goals.** Goal observations are always rendered in the **current** appearance context.

### 5.3 Frozen encoder (`encoder.py`)

z = E(o) = tanh(W₂ tanh(W₁ o + b₁)), with W₁, W₂ ∈ R^{64×64} ~ N(0, 1/64) · 1.5 and b₁ ~ N(0, 0.1²). Drawn once per seed from `encoder_seed = 1000 + seed`. Never updated.

### 5.4 Ledger dynamics model (`ledger.py`)

This follows `pilots_2026-12-07/release2.py`. Defaults:
- **Source data.** 40,000 transitions with s uniform on the domain, a uniform on [−1,1]², context (c, d) = (base, base). Canonical code u = z (identity lens). Hold out a separate set of 4,000.
- **Centres.** Capacity N_max = 3072 slots. Activate the first N₀ = 2048, chosen as a uniform random subset of source codes. The rest are reserved for growth.
- **Bandwidth.** bw = mean squared distance from 500 random active centres to their 16 nearest other active centres. Compute once and keep fixed.
- **Features.** r(u) = top-k (k = 16) over active centres of exp(−‖u − c_j‖² / bw), renormalised by softmax over the top-k logits −d²/bw. Inactive slots get 0. φ(u, a) = [r(u); r(u) · a₁; r(u) · a₂] ∈ R^F, with F = 3 · N_max.
- **Statistics.** G = Σ φφᵀ ∈ R^{F×F} and Y = Σ φ (u′ − u)ᵀ ∈ R^{F×D}, both float64. Solve W = (G + αI)⁻¹ Y with α = 1e−3, using a Cholesky factorisation (cache it). Prediction: Δ̂ = Wᵀφ.
- **Noise and variance.** σ₀² = mean of squared residual over all dimensions and held-out source transitions. Predictive variance (diagonal approximation): v(u, a) = σ₀² · (1 + Σ_j φ_j² / (G_jj + α)). An exact variant using the Cholesky factor is optional and used in test T6.
- **Release flag.** Threshold τ₉₅ = 95th percentile of the squared residual ‖u′ − u − Δ̂‖² on held-out source.
- **Coverage.** κ(u) = Σ_j r_j(u) · G_{jj}, over the first block of φ. Threshold κ_min = 5th percentile of κ over held-out source codes. A code is *familiar* if κ ≥ κ_min.
- **Operations** (all exact, no gradient training):
  - `add(U, A, U′)`;
  - `release(S)`: zero the rows and columns of G, and rows of Y, for all three feature blocks of each centre in S;
  - `grow(codes)`: activate new centre slots at the given codes, capped at 256 per change episode;
  - `solve()`;
  - `snapshot_rows(idx)` and `restore_rows(idx, saved)`: used for reversibility (§5.9).

### 5.5 Lens (`lens.py`)

- **Form.** L_θ(z) = z + P Qᵀ z + b, with P, Q ∈ R^{D×r}, r = 8, b ∈ R^D.
- **Initialisation.** P = 0, Q ~ N(0, 0.01²), b = 0, so L is approximately the identity.
- **Jacobian.** J = I + PQᵀ, and log|det J| = log|det(I_r + QᵀP)| (matrix determinant lemma). If det(I_r + QᵀP) ≤ 1e−6, treat the lens as invalid and give it score +∞.
- **Inverse.** Not needed: the planner works in canonical space.
- **Fit (dynamics-anchored).** The ledger is held fixed. On a buffer B of raw transitions (z, a, z′), minimise

  J(θ) = −(1/|B|) Σ_B [ℓ(L z, a, L z′) + log|det J|] + λ_θ ‖θ‖², with λ_θ = 1e−4,

  where ℓ is the Gaussian log-density with mean L z + Δ̂(L z, a) and variance v(L z, a)·I. Gradients flow through the RBF weights; the top-k index selection is treated as constant per step.
- **Optimiser.** Adam, learning rate 3e−3, full batch. 300 steps from initialisation; 100 steps when warm-starting from the previous fit of the same hypothesis.

### 5.6 Likelihood of a transition under a hypothesis

For a hypothesis h with lens θ_h (identity if none) and ledger state 𝓛_h:

ℓ_h(z, a, z′) = log N(L_h z′; L_h z + Δ̂_h(L_h z, a), v_h(L_h z, a)·I) + log|det J_h|.

This is a proper density over raw codes. The log-det term makes it impossible to win by shrinking codes, and the predictive variance v_h makes unfamiliar codes expensive.

### 5.7 Alarm (`audit.py`)

- **Surprise.** s_t = −ℓ_current(z_t, a_t, z_{t+1}). Standardise with the mean and standard deviation from 1,000 held-out source transitions: e_t = (s_t − μ_s) / sd_s.
- **CUSUM.** C_t = max(0, C_{t−1} + e_t − k), with k = 0.5. Alarm when C_t > h.
- **Calibrating h.** On dev seeds only (0–2), set h to the smallest value giving zero alarms over 20,000 stationary transitions of condition C11. Freeze it for all test runs and record it.
- **On alarm:** open a change episode (§5.8) with buffer B = ∅ and reset C_t = 0. No new alarm is raised while an episode is open.

### 5.8 Hypotheses and prequential arbitration (`arbitrate.py`)

**Hypothesis set,** created at alarm time from the current committed model M:
- `H0` (keep M);
- `HR_k` (recall library entry k, for each of up to the 8 most recent entries plus the source entry; applied as-is, never fitted);
- `HL` (lens refit on B; M's ledger unchanged);
- `HP` (identity lens relative to M's lens; page release and growth on B);
- `HLP` (lens refit on B, then pages on what remains).

All non-recall hypotheses start from M's lens and ledger.

**HP fit on buffer B:**
1. Under the hypothesis's current lens, compute canonical codes for B and the squared residuals against M's ledger.
2. Flagged set: residual > τ₉₅. Release set S = centres with weight > 1e−3 in any flagged transition.
3. Snapshot the rows for S into the hypothesis's drawer, then `release(S)`.
4. `grow` a centre at every canonical code u in B with κ(u) < κ_min, subject to the cap.
5. `add` all of B, then `solve`.

Each refit recomputes from M's ledger and the whole of B. Never apply releases incrementally on top of an earlier refit.

**HLP fit:** fit the lens as in HL, then apply the HP procedure under the new lens.

**Prequential scoring.** Process B in arrival order in blocks of m = 16 transitions. For block j:
1. Each hypothesis predicts block j using only the fit obtained from blocks < j. For the first block, fitted hypotheses equal H0.
2. Add Lj(h) = −Σ_{block j} ℓ_h to the cumulative code length CL(h).
3. Refit schedule: lens hypotheses (HL, HLP lens) after every block; page hypotheses (HP, HLP pages) after every 4th block (every 64 transitions).

**Commit rule.** After each block, let h* = argmin CL and margin = CL(second best) − CL(h*).
- If |B| ≥ 32 and margin ≥ Δ = 10 nats: commit h*.
- If |B| reaches 1,024: commit h* and log it as forced.
- While undecided, the planner uses h* (log as provisional).

**On commit:**
- h*'s model becomes M; close the episode.
- Push a library entry: lens θ, the list of released and grown centre ids, the saved rows from before the edit, and a hash of the resulting ledger rows.
- Committing a recall restores that entry exactly.
- The source entry (identity lens, original ledger) always exists and is never removed.

### 5.9 Library and exact recall (`library.py`)

- **Entry contents.** `{id, t_commit, lens_params, edits: [(slot_ids, saved_G_rows, saved_Y_rows, post_G_rows, post_Y_rows)]}`. Rows are full-length F in float32. G is symmetric, so restoring rows also restores columns.
- **Recall.** Restore the stored rows and columns for every slot touched by any edit since the target entry, re-solve, and set the lens.
- **Required property (test T4).** Recall reproduces the target entry's W to a relative error ≤ 1e−5.
- **Memory.** Log the library size in bytes.

### 5.10 Planner and evaluation (`planner.py`, `evaluate.py`)

- **Planner.** Random shooting: NC = 64 candidate sequences of horizon H = 8, actions uniform on [−1,1]². Candidates are generated from a per-episode seed. Score = ‖û_H − L(E(o_goal))‖², with the rollout in canonical space under the model in use (committed, or provisional h*). Execute the best sequence open-loop in the true current world.
- **Evaluation episodes.** These never feed the learner.
  - Region set P: start and goal uniform in P.
  - Region set U: start and goal uniform in U_far.
  - 100 episodes per region set per evaluation point, with fixed seeds per (seed, eval index).
  - Outcome: final true distance ‖s_H − s_goal‖.
  - Oracle candidate: best of the same 64 candidates under true dynamics, logged as d*.
- **Oracle refit model (B10).** A ledger built from scratch on 40,000 transitions of the current world (current c and d), with identity lens and the same centres procedure. Its evaluation distances d_oracle_P and d_oracle_U define recovery.

## 6. Baselines (`baselines/`)

All baselines share pretraining, the stream, the evaluation schedule and the alarm unless stated.

| ID | Name | Specification |
|---|---|---|
| B0 | Frozen | Source ledger, identity lens, never updated. No alarm. |
| B1 | FTL (never forget) | Add every deployment transition to the ledger statistics; solve every 64 transitions. No release, no lens. No alarm. |
| B2 | A06 release only | At alarm, commit HP immediately and keep refitting on the growing buffer as in §5.8 (no arbitration). |
| B3 | Lens only | At alarm, commit HL immediately; refit continually. |
| B4 | Joint lens + pages always | At alarm, commit HLP immediately; refit continually. This is the Sandwich-style joint repair. |
| B5a | Neural TTA | MLP predictor on z: [z; a] → 256 → 256 → D, SiLU, residual output. Pretrain 3,000 Adam steps (learning rate 1e−3, batch 256) on source. During deployment, after every 16 transitions, take 20 Adam steps on all deployment data so far (persistent, JEPA-TTT style). No alarm needed. |
| B5b | Neural TTA + replay | As B5a; each update batch mixes 1:1 with a fixed buffer of 2,000 source transitions. |
| B6 | Neural residual sandwich | Frozen B5 MLP plus an input residual (same parametrisation as the lens, without log-det) and an output residual (D → 64 → D, zero-initialised last layer). Both are updated jointly by prediction MSE, 20 Adam steps (learning rate 1e−3) per 16 transitions, persistent. |
| B7 | Repair-based attribution | Same hypotheses as OLL. When \|B\| = 128, fit each on all of B and pick the lowest in-sample mean squared residual (no log-det, no variance, no prequential split). Commit. |
| B8 | Oracle attribution | At alarm, commit the ground-truth family (§7 table) and refit continually. This is an upper bound for attribution. |
| B9 | Paired-lens oracle | Appearance conditions only. A lens MLP (D → 128 → D) fitted on paired (z_current(s), z_source(s)) over 4,096 states, with the ledger unchanged. This is an upper bound for lens capacity. |
| B10 | Oracle refit | As in §5.10; defines the recovery thresholds. |

## 7. Conditions and stream protocol (`streams.py`)

**Stream.** T = 2,048 deployment transitions after pretraining.
- Each transition: draw the state s_t uniformly from P with probability 1 − p_other, otherwise uniformly from U. Draw the action uniformly. Step the true current world.
- This is an i.i.d., reset-based stream: a deliberate simplification.
- Default p_other = 0.3.
- Change at t_c = 256 (transitions 0–255 are stationary warm-up). Reversion, where applicable, at t_r = 1,280.
- Evaluation every 64 transitions, from t = 192 to t = 2,048.

| ID | World | Change at t_c | Reversion at t_r | Ground-truth family | Notes |
|---|---|---|---|---|---|
| C1 | default | d = patch_reverse | — | HP | Pilot condition |
| C2 | default | d = patch_friction | — | HP | |
| C3 | default | d = global_gain | — | HP | Global dynamics change |
| C4 | default | c = lighting | — | HL | |
| C5 | default | c = chanperm | — | HL | |
| C6 | default | c = repaint | — | HP (with growth) | A global lens cannot fix a local look change; correct behaviour is to treat it as new places |
| C7 | default | c = lighting and d = patch_reverse | — | HLP | Mixed |
| C8 | default | c = lighting | back to base | HL, then HR(source) | Recurrence of appearance |
| C9 | default | d = patch_reverse | back to base | HP, then HR(source) | Recurrence of physics |
| C10a | symmetric | c = mirror | — | ambiguous | Observationally equivalent to C10b |
| C10b | symmetric | d = xflip_action | — | ambiguous | Observationally equivalent to C10a |
| C11 | default | none | — | no alarm | False-alarm control |

- **p_other sweep:** C1, C4 and C7 at p_other ∈ {0, 0.2, 0.5}, in addition to the default 0.3.
- **Seeds:**
  - dev seeds 0–2, used only for calibrating h (§5.7) and debugging;
  - test seeds 10–19, used for every reported number.
  - All randomness (render, encoder, centres, stream, evaluation, candidates) derives from the seed through named generators.

**Verify C10 equivalence (test T7).** The equivalence holds because M·f_sym(M·s) = f_sym(s) and the domain and clipping are symmetric under M. Run the check with process noise ε = 0, on 10,000 random (s, a) pairs:
- C10a: the codes of the next state under mirror rendering;
- C10b: the codes, under base rendering, of the next state under xflip_action dynamics, started from state M·s;
- these must agree up to state relabelling: z_C10a(s, a) = z_C10b(Ms, a), to within 1e−6.

If not, stop and report (**DECISION POINT**).

## 8. Metrics and logging (`metrics.py`)

**Per evaluation point t:** d_P(t), d_U(t), d*_P(t), d*_U(t), the model in use (committed or provisional, and which hypothesis), and canonical one-step NLL on 500 fresh held-out transitions each from P and U of the current world.

**Recovery time R.** The first evaluation t ≥ t_c with d_P(t) ≤ 1.1 · d_oracle_P and d_U(t) ≤ 1.1 · d_oracle_U, holding for 2 consecutive evaluations. Report t − t_c. Censor at T − t_c.
- For C8 and C9, also report R_rev, measured from t_r against the source oracle.
- For C3, C4, C5 and C7, use the region sets as defined; both must recover.

**Damage** (C1, C2, C6, where U's physics and look are unchanged): max over t ≥ t_c of (d_U(t) − d_U(t_c − 64)) / d_U(t_c − 64).

**Attribution, per change episode:** committed family, t_alarm, t_commit, margin, forced flag, number of provisional switches, and CL(h) traces for every hypothesis.
- **Correct** = committed family equals the ground truth in §7.
- Recall of a stored entry counts as correct for a reversion.

**False alarms:** count of alarms in warm-up and on C11.

**Cost:** wall-clock time per run, peak RAM, library bytes.

**Output.** One JSON line per (condition, p_other, seed, method), appended to `results/runs.jsonl`:

```
{"run_id", "condition", "p_other", "seed", "method", "h_cusum",
 "evals": [{"t", "d_P", "d_U", "dstar_P", "dstar_U", "nll_P", "nll_U", "model_in_use", "provisional"}],
 "episodes": [{"t_alarm", "t_commit", "family", "margin", "forced", "switches", "cl": {"H0": [...], "HL": [...], ...}}],
 "summary": {"R", "R_rev", "damage", "attribution_correct", "false_alarms", "wall_s", "lib_bytes"}}
```

## 9. Hypotheses, gates and the analysis to produce

Compute every statistic on test seeds 10–19 with paired bootstrap (10,000 resamples over seeds). Report mean and 95% CI. Produce `results/REPORT.md` with one table per gate, plus figures of d_P(t) and d_U(t) for every condition and method.

**G0 — engineering tests.** All must pass before any experiment. Implement them in `tests/` with pytest.

| Test | What it checks | Pass criterion |
|---|---|---|
| T1 | Ledger and release reproduction: C1, p_other = 0, B2 | d_P at t_c + 512 ≤ 1.2 · d_oracle_P, and d_U within 5% of its pre-change value |
| T2 | Lens recovery on a synthetic code-space shift: z ↦ Az + b applied directly to codes, A = I + U Vᵀ (rank 4, ‖UVᵀ‖₂ = 0.3), b ~ N(0, 0.1²); HL on 256 transitions | Relative error of the recovered map ≤ 5% on held-out codes, and planning within 5% of pre-change |
| T3 | Anti-collapse: fit HL on C1 buffers (local physics) with and without the log-det term | With log-det: det J ∈ [0.8, 1.25]. Report the value without log-det. If collapse does not appear without log-det, report it; this is not a failure |
| T4 | Exact release and recall | Restored W within relative error ≤ 1e−5 |
| T5 | False alarms | 0 alarms on C11 over 20,000 transitions on dev seeds, with the calibrated h |
| T6 | Variance approximation | Correlation between the diagonal and exact predictive variance ≥ 0.9 on 1,000 held-out codes (report the value) |
| T7 | C10 equivalence | As in §7 |
| T8 | Determinism | Two runs with the same seed give byte-identical JSON summaries |

**G1 — attribution (H1).** At p_other = 0.3, OLL's committed family is correct in:
- ≥ 90% of change episodes, pooled over C1–C5;
- ≥ 80% on C7;
- ≥ 80% on C6;
- ≥ 90% on the reversions of C8 and C9 (recall of the source entry).

Also report accuracy as a function of p_other on C1, C4 and C7 (no threshold; p_other = 0 is expected to be hard).

**G2 — recovery speed (H2).** Let the comparison set be the best per condition of {B2, B3, B4, B5a, B5b, B6}.
- **Appearance and mixed conditions (C4, C5, C7):** OLL's median R ≤ 0.5 × that best, with the CI of the ratio below 1.
- **Physics conditions (C1, C2, C3):** OLL's median R ≤ 1.25 × that best.

**G3 — no damage (H3).** On C1, C2 and C6: mean damage ≤ 5% and CI upper bound ≤ 8%.

**G4 — recurrence (H4).** On C8 and C9: R_rev ≤ 32 transitions in ≥ 90% of seeds. Report every baseline's R_rev.

**G5 — the principled score is needed (H6).** On episodes pooled over C1–C5 and C7:
- B7's attribution accuracy must be at least 20 percentage points below OLL's;
- each of ablations A1–A3 (§10) must lose at least 10 points.

If not, report that the simpler selection suffices.

**H5 — ambiguity (report only, no gate).** On C10a and C10b:
- the committed family and margin;
- planning recovery, which must satisfy the G2 recovery criterion whichever family is chosen.

Expected: the same family (HL, cheaper) in both, because the data are identical.

**Decision rule for the research lead.** Proceed to Stage 2 if:
- G0–G3 pass; and
- G4 or G5 passes.

Otherwise, park and report which gate failed. Do not tune hyperparameters on test seeds. Every hyperparameter is fixed by this spec, except h, which is calibrated on dev seeds.

## 10. Ablations (C1, C4, C7; test seeds; OLL only)

| ID | Change |
|---|---|
| A1 | Drop the log-det term |
| A2 | In-sample selection: fit every hypothesis on all of B at each block and score that same data |
| A3 | BIC selection: in-sample negative log-likelihood + (k/2) log \|B\|. k counts lens parameters 2Dr + D, page parameters 3D · (\|S\| + \|grown\|), and both for HLP |
| A4 | Constant variance: v = σ₀² everywhere |
| A5 | Lens rank r ∈ {2, 8, 32, 64}, where r = 64 means full rank via P = full, Q = I |
| A6 | Nonlinear lens: z + MLP(z), D → 64 → D, zero-initialised output; log-det by `torch.linalg.slogdet` of the per-sample Jacobian |
| A7 | Commit margin Δ ∈ {3, 10, 30} |
| A8 | Block size m ∈ {8, 16, 32} |
| A9 | Process noise σ_s = 0.02, with τ₉₅, σ₀ and h recalibrated on dev seeds |

## 11. Implementation plan

**Location.** `projects/N3_continual_world_models/a08_oll/`

```
a08_oll/
  world.py  render.py  encoder.py  ledger.py  lens.py  audit.py
  arbitrate.py  library.py  planner.py  evaluate.py  streams.py  metrics.py
  baselines/  b0_frozen.py ... b10_oracle_refit.py
  configs/  default.yaml  conditions.yaml  ablations.yaml
  run.py          # python run.py --condition C4 --p_other 0.3 --seed 10 --method OLL
  sweep.py        # builds the job list in §7/§10 and runs it with a process pool; resumable (skips run_ids already in runs.jsonl)
  report.py       # builds results/REPORT.md and figures from runs.jsonl
  tests/          test_t1 ... test_t8
  results/
```

**Reference code.** `pilots_2026-12-07/env.py` (world and planner) and `pilots_2026-12-07/release2.py` (ledger and release). Port them; don't import them. The world here differs (single domain, patch P), so pilot numbers will not match exactly.

**Numerics.**
- torch on CPU. Ledger G, Y and solves in float64; everything else float32.
- `torch.set_num_threads(1)` per worker. Parallelise across runs, not within them.
- Cache the Cholesky factor and update it only when G changes.

**Compute estimate.** About 5–15 minutes per OLL run on one core. The full Stage 1 grid comes to roughly:
- 18 condition variants × 10 seeds for OLL and 11 baselines;
- plus 3 conditions × 10 seeds × 9 ablations.

That is about 150–250 CPU-hours, or roughly 10–16 hours on 16 cores. Run the G0 tests and dev seeds first (under 1 hour).

**Order of work:**
1. Implement components and tests T2–T8.
2. Run T1.
3. Calibrate h on dev seeds.
4. Run the main grid.
5. Run ablations.
6. Write the report.

Commit `results/runs.jsonl`, `results/REPORT.md` and the figures.

**What to report when something fails.** Don't fix it by changing the method. Report the failing test or gate with its numbers, logs and a minimal reproduction. Then continue with the parts that don't depend on it.

## 12. Stage 2 — pretrained JEPA world model (conditional; do not start without the research lead's go-ahead)

**Prerequisites.**
- Stage 1 decision rule met.
- N3-A06 Gate 2a met: the ledger on frozen JEPA latents plans within 10% (absolute) success of the model's own neural predictor.

**Defaults.** Each is a **DECISION POINT** to confirm before starting.
- **World model.** A public LeWM checkpoint if available. Otherwise DINO-WM with frozen DINOv2 features. Use a pooled global latent. If its dimension exceeds 128, use a fixed PCA to 64 dimensions fitted on source latents.
- **Environments and shifts.** The AdaJEPA benchmark environments PointMaze-Medium and PushT, with their appearance shifts (lighting, colour, noise, background) and dynamics shifts (damping, mass), single and compound.
- **Local shift.** Add a local-friction patch in PointMaze (raise floor friction in one maze region). This needs a MuJoCo modification. **DECISION POINT**: confirm feasibility before starting.
- **Method.** OLL unchanged: same lens family, ledger with N₀ chosen by the A06 Gate 2a study, same arbitration.
- **Baselines.** Frozen, AdaJEPA, JEPA-TTT, Sandwich-Residuals, ALRA, A06 release-only, lens-only, and B7-style repair attribution.

**Metrics.**
- Planning success rate over time under each shift and compound shift.
- Attribution accuracy against the known shift type.
- Recovery episodes.
- Damage on unshifted tasks or regions.
- Number of adapted parameters.

**Stage 2 gates:**
- attribution ≥ 80% on single-cause shifts;
- success ≥ the best baseline on compound shifts, with fewer adaptation transitions (paired CI);
- no measured damage on unshifted tasks.

## 13. Known risks: report, don't patch

1. **The lens cannot invert realistic appearance changes.** The rendering-plus-encoder nonlinearity may be too strong for a rank-8 affine lens. Symptom: C4 and C5 commit HP, and B9 is far better than HL. Report the A5 and A6 results; the research lead decides on lens capacity.
2. **Low p_other makes local physics changes and aliasing lenses indistinguishable.** That is expected at p_other = 0. Report the curve.
3. **Growth cap reached** (C6, C3). Log it; don't raise the cap.
4. **Ledger solve cost.** If a run exceeds 60 minutes, report profiling before changing N₀.
5. **Prequential ties.** Hypotheses with identical predictions (for example HL ≈ H0 when nothing has changed) can produce near-zero margins and forced commits. Log them.

## 14. Future derivatives (out of scope now)

- An action lens (ALRA-like) as a third edit family, to separate actuation changes from environment physics.
- Local lenses for local appearance changes.
- Using the CL(h) traces as a calibrated "what changed" report for humans.
- Sequential tests with error guarantees instead of a fixed Δ.
- Encoder-level updates when appearance changes merge previously distinct states (detectable as persistent unexplained ambiguity).

---

## Amendment v1.1 (2026-12-08): after batch-1 G0 results. Overrides earlier sections where they conflict

**Batch-1 results (implementation agent, E01).**

| Test | Measured | Result |
|---|---|---|
| T4 | W relative error 1.7e−6 | pass |
| T7 | max difference 0 | pass |
| T2 | map relative error 0.375; planning ratio 0.616/0.612 | fail |
| T3 | det J = 0.0079 with log-det; −0.0003 without | fail |
| T6 | correlation 0.654 | fail |

The implementer's diagnosis is accepted: these are defects in the spec, not in the code. The research lead reproduced them in a sandbox on the pilot world with N₀ = 1024 and 256-transition buffers. With the v1.0 objective:
- no shift: det J grew to 2196;
- C1-like local reversal: det J collapsed to 1.5e−4.

### V1. Likelihood replaced (overrides §5.5 and §5.6; the log-det term is removed)

**Root cause.** v1.0 fixed an isotropic noise variance in canonical space, independent of the lens. A correct change of variables needs canonical noise J Σ Jᵀ. Without it, the score is not invariant to rescaling. The lens therefore gains by expanding directions whose real noise is below the isotropic value, and by shrinking directions with large residuals.

**New rule.** Every hypothesis is scored as a predictive model of the **raw next code**, with noise defined in raw code space, where it physically lives.

Prediction: ẑ′ = z + A⁻¹ Δ̂(A z + b, a), where A = I + PQᵀ. Compute A⁻¹x = x − P (I_r + QᵀP)⁻¹ Qᵀ x (Woodbury). For an identity lens this reduces to z + Δ̂(z, a).

Covariance: Σ(z) = diag(σ_d² + (1 − w(u)) · s_d²), with u = A z + b, where:
- σ_d² = per-dimension variance of one-step residuals on held-out source transitions;
- s_d² = per-dimension variance of source displacements z′ − z;
- w(u) = sigmoid((log κ(u) − log κ_min) / 0.5) is the familiarity weight (§V2).

Score: ℓ_h(z, a, z′) = log N(z′; ẑ′_h, Σ_h(z)). No log-det term.

Lens fit: minimise −mean_B ℓ + λ_θ ‖θ‖², with the same optimiser and steps as §5.5.

**Sandbox verification.** Pilot world, N₀ = 1024, 256-transition buffers, v1.1 objective without familiarity gating:

| Case | Result |
|---|---|
| No shift | det J = 1.11 (v1.0: 2196); raw MSE 0.0341 vs identity 0.0324 |
| Synthetic code-space shift | Raw MSE 0.0361 vs 0.0371 for the true inverse lens (identity: 0.0397) |
| C1-like reversal | No collapse (det J 41–59) |

### V2. Predictive-variance term removed; familiarity defined by kernel mass (overrides §5.4 noise, variance and coverage; replaces T6)

**Sandbox result.** On 500 held-out codes plus 500 shifted, off-support codes:
- the exact Bayesian predictive variance barely separates familiar from unfamiliar codes (AUROC 0.54; medians 0.065 vs 0.075);
- the diagonal approximation does not either (AUROC 0.51; rank correlation with exact 0.67);
- a local-block approximation is worse (rank correlation 0.21).

The cause is the top-k softmax renormalisation of the features: every code activates its nearest centres at full weight, so every code looks covered.

**New definition.** Familiarity uses the **unnormalised kernel mass** κ(u) = Σ over the 16 nearest active centres of exp(−‖u − c_j‖² / bw). κ_min = 5th percentile of κ over held-out source codes. In the sandbox this separated in-support from off-support codes perfectly (AUROC 1.000; 100% of off-support codes below κ_min). Use κ both for w(u) (V1) and for the growth rule (§5.8, HP step 4).

**T6 is replaced by T6′:** AUROC of −κ for separating 1,000 held-out source codes from 1,000 codes rendered in the `lighting` context must be ≥ 0.95.

### V3. T2 criterion replaced

The lens is identifiable only on the code manifold (codes come from a 2-D state) and only up to symmetries of the dynamics, so map error is the wrong target.

**New T2.** On 2,000 held-out shifted transitions, both must hold:
- raw one-step MSE of the fitted lens ≤ 1.1 × that of the true inverse lens;
- planning within 5% of pre-change.

Report map error as a diagnostic only.

### V4. T3 criterion replaced

| Test | Setup | Pass criterion |
|---|---|---|
| T3a | No-shift buffer (256 source transitions) | det J ∈ [0.8, 1.25], and lens raw MSE within 5% of identity |
| T3b | v1.0 negative control: the v1.0 objective on the same buffers | Must reproduce the expansion or collapse; record the values. This guards against regressions to the old objective |
| T3c | C1 buffer | No collapse: det J > 0.1. The lens may legitimately reshape here; see V5 |

### V5. New G0 test T9: attribution feasibility before batch 2 (dev seeds only, about 1 CPU-hour)

**Why.** The sandbox (N₀ = 1024) found two things that can break attribution.

First, a global lens can partly explain a local physics change. Raw MSE in the changed region / unchanged region:

| Change | Identity | Lens | Pages |
|---|---|---|---|
| Patch reversal | 2.55 / 0.037 | 0.80 / 0.19 | 0.19 / 0.36 |
| Constant push | 0.58 / 0.034 | 0.30 / 0.051 | 0.26 / 0.29 |

Second, page release leaked badly into unchanged states at this coarser centre count (see the Pages column). With 70/30 visitation, pages win on the reversal but the lens wins on the push. That is the wrong attribution. The spec's N₀ = 2048 is more local, so this must be checked at spec settings before the expensive grid.

**Procedure.**
- Conditions: C1, C2, C4, C5, C7 and C12 (V6), at p_other = 0.3, on dev seeds 0–2.
- Fit HL, HP and HLP once on the first 256 post-change transitions.
- Score raw NLL (V1) on 2,000 fresh transitions with the same visitation mix. Report the changed and unchanged regions separately as well.

**Pass:** the ground-truth family has the best mixed-visitation NLL in ≥ 2 of 3 seeds for C4, C5, C7 and C12.

C1 and C2 are reported but do not gate. Linear action-response changes are close to relabelings: reversing the controls equals relabelling states by a point reflection when the drift field is ignored. A lens is therefore a legitimate partial explanation for them.

**If T9 fails for physics conditions and the page leakage into unchanged regions is large,** apply V7 and rerun T9 once. If it still fails, this is a **DECISION POINT**: report and stop.

### V6. New condition C12 (adds to §7)

| ID | World | Change at t_c | Ground truth | Notes |
|---|---|---|---|---|
| C12 | default | d = `patch_current` | HP | Inside P, after the normal step, add +0.10 to x (then clip). This is a constant push with no matching relabeling, because 0.10 exceeds the maximum drift magnitude 0.06 |

### V7. Page-release selectivity (pre-registered fallback; use only if triggered by V5)

In the HP fit (§5.8, step 2), release centre j only if at least 50% of its activation mass over B comes from flagged transitions. In plain terms: release a page only when most of its recent evidence contradicts it.

### V8. Gate and ablation changes

- **G1 (overrides §9):** correct attribution ≥ 90% pooled over C4, C5 and C12, and ≥ 80% on C7. C1–C3 attribution is report-only (V5 rationale). C6 and the C8/C9 reversion criteria are unchanged.
- **G2 and G3:** unchanged. They do not depend on attribution labels, and they still cover C1–C3.
- **A1:** redefined as the v1.0 canonical-space objective, used as a negative control.
- **A4:** redefined as "no familiarity gating" (w ≡ 1).

### V9. Order of work from here

1. Apply V1–V2 to the components.
2. Rerun T2, T3a–c, T6′, T4 and T7 as regressions.
3. Run T9.
4. Report.

Batch 2 (arbitration loop, baselines, main grid) starts only after all G0 tests including T9 pass, or after the research lead decides at a DECISION POINT.

**Changelog.** v1.0 (2026-12-08 AM): initial. v1.1 (2026-12-08 PM): V1–V9.

---

## Amendment v1.2 (2026-12-10): T9/G1 labels revised after dev-seed evidence. Overrides v1.1 V5 and V8 where they conflict

**Basis (dev seeds 0-2 only; test seeds untouched).** Under the fixed v1.1 pipeline, T9 passed 1/4 (C4 only). Capacity sweeps (A5 r=2/32/64) did not change this; A6 not runnable; `hlp_superset` (in-sample selection) did not help and is NOT adopted. Findings: (i) a rank-8 affine lens inverts `lighting` (C4) but not `chanperm` (C5); growing pages explains C5 and mixed C7 better than any lens, as C6 already assumes; (ii) a constant push (C12) is partly absorbed by a lens bias, and HLP is the best held-out predictor there. The v1.1 ground-truth labels for C5, C7, C12 were therefore not identifiable under this hypothesis set. **This revision is post hoc with respect to dev seeds 0-2; it is validated on fresh dev-B seeds 3-5 before any test-seed run.**

**W1. Accepted families (replaces §7 "Ground-truth family" for attribution scoring).**

| Cond | Accepted committed families | Rationale |
|---|---|---|
| C4 | HL | lens-invertible appearance |
| C5 | HP, HLP | non-invertible appearance: treated as new places (like C6) |
| C6 | HP, HLP | unchanged |
| C7 | HP, HLP | mixed |
| C12 | HP, HLP | local physics; a lens may absorb part, pages needed |
| C1, C2, C3 | report-only | unchanged (v1.1 V8) |
| C8/C9 reversions | recall of source entry | unchanged |

**W2. G1 (replaces v1.1 V8 G1).** At p_other = 0.3: committed family in the accepted set for >= 90% of episodes pooled over C4, C5, C12, and >= 80% on C7; C6 >= 80%; C8/C9 reversions >= 90%. Additionally report a **lens-vs-pages confusion table** (rows: condition; columns: committed family) so the narrowed claim is visible: OLL separates *lens-invertible appearance change* (HL) from *changes needing local pages* (HP/HLP). It does not separate non-invertible appearance change from physics change.

**W3. T9 gate (replaces v1.1 V5 pass rule).** For C4, C5, C7, C12 the T9 winner (best mixed-visitation raw NLL among HL, HP, HLP; H0 excluded) lies in the accepted set in >= 2 of 3 seeds, on dev seeds 0-2 **and** on dev-B seeds 3-5. C1, C2 report-only.

**W4. Claim narrowed.** Paper-level claim (RESEARCH.md): "attribute lens-invertible appearance change vs changes needing local pages", not "perception vs physics" in general. G5 (principled score vs B7/A1-A3) and G2-G4 unchanged.

**W5. Not adopted:** hlp_superset; any lens regularisation change (open: T3a fails, lens det J up to ~19; to be reported in the G0 table as a known failure, with A5/A6 results). **DECISION POINT** for the research lead before test seeds: accept T3a as a known G0 failure or amend T3a.

---

## Amendment v1.3 (2026-12-10): research-lead decisions before batch 2. Final for all test seeds

**Context.** The implementation agent's v1.2 is kept in `experiments/E01`. It widened the accepted families (C4: HL; C5, C7, C12: HP or HLP) after seeing dev seeds 0–2, and then confirmed T9 on fresh dev-B seeds 3–5: 3/3 winners in the accepted set on each of C4, C5, C7 and C12.

Winner counts over seeds 0–5:

| Condition | HL | HP | HLP |
|---|---|---|---|
| C1 | 0 | 0 | 6 |
| C2 | 5 | 1 | 0 |
| C4 | 6 | 0 | 0 |
| C5 | 0 | 5 | 1 |
| C7 | 0 | 6 | 0 |
| C12 | 0 | 0 | 6 |

What this shows and what it does not:
- **Shown.** A lens-invertible global appearance change goes to the lens. Local physics changes do not go to the lens alone.
- **Not shown.** A non-invertible appearance change (C5) is not separated from physics.
- **The mixed cause is missed.** C7 (lighting plus patch reversal) goes to HP 6/6, never HLP.
- **Margins** are thin on C5 and C2.

v1.2 is accepted with the decisions below.

### D1. T3a is accepted as a known G0 failure, not amended

T3a (no-shift buffer, 256 transitions): det J = 0.654 against [0.8, 1.25], and raw MSE ratio 1.09× against 1.05×. This shows the lens overfits small buffers. Report it in the G0 table as failed, with the reason.

Track its consequences in batch 2:
- report det J and the held-out raw-MSE ratio against identity for every committed lens;
- report the committed family of any alarm on C11;
- report any HL or HLP commit on C1, C2 and C12.

### D2. Margin units, before batch 2 starts (no gate)

Re-express the T9 winner-to-runner-up margins as **mean nats per transition** and as **totals**. For each condition, state the number of transitions after which the prequential margin would be expected to reach Δ = 10, assuming the per-transition gap stays constant.

If the C5, C2 or C12 gaps are below 0.01 nats per transition, label those conditions "effectively tied" in every report. Their OLL commits are expected to be forced.

### D3. G1 is reported two ways

- **Gating:** v1.2 accepted sets.
- **Report-only, alongside it:** strict v1.1 labels: C5 → HL, C7 → HLP, C12 → HP.

Include confusion tables for both. No result is to be described as "attribution" without stating which labelling it uses.

### D4. Pre-registered predictions (written before any test seed)

| Gate | Condition(s) | Expected |
|---|---|---|
| G1 | v1.2 labels | Pass |
| G1 | strict labels | Fail on C5 and C7 |
| G2 | C4 | Pass (≤ 0.5× the best baseline) |
| G2 | C5, C7 | **Fail** (pages relearn a global appearance change region by region) |
| G2 | C1, C2, C3, C12 | ≤ 1.25× the best baseline |
| G3 | C1, C2, C6 | Pass |
| G4 | C8, C9 | Pass (recall of the source entry) |

Recording these now makes any deviation in either direction informative.

### D5. Pre-registered, report-only ablation A10: trimmed lens in HLP

Purpose: test why C7 is missed.

Procedure: fit the HLP lens as specified; compute per-transition raw residuals; refit the lens on the 70% of B with the lowest residuals; then run the HP procedure on all of B.

Run it on C4, C7 and C12 with test seeds 10–19, OLL arbitration otherwise unchanged. Report attribution and recovery R. It does **not** replace the default HLP and does not affect any gate.

Interpretation, for the research lead only:
- if A10 moves C7 to HLP and speeds recovery in U, the miss is caused by physics transitions contaminating the lens fit;
- if not, the lens and pages cannot share a mixed change in this form.

### D6. Lens capacity

C5 is expected to be capacity-limited. B9 (paired-lens oracle), A5 (rank sweep) and A6 (nonlinear lens) already test this; run all three on C5 as well as C4 and C7.

### D7. Freeze

v1.3 is final for test seeds 10–19. No label, criterion, threshold or default may change once any test-seed run has started. Any later change is a new version, with its results reported separately and marked post hoc.

**Changelog.** v1.2 (implementation agent, 2026-12-09/10): widened accepted families, two-group T9 gate, confusion table. v1.3 (2026-12-10): D1–D7.
