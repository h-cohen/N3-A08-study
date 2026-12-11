"""Diagnostic (dev seeds only): T9 with alternative lens capacity.

A5: lens rank r in {2, 32, 64} (r=8 is already in results/t9.md).  r=64 is full
rank via P free and Q = I (spec sec 10 A5).  A6: nonlinear lens z + MLP(z),
D -> 64 -> D, zero-initialised output (spec sec 10 A6).  V1 needs the inverse
of the lens in the raw prediction; it is inverted by fixed-point iteration
x <- y - MLP(x) (brief).  If the fixed point does not converge (max |L(x) - y|
above CONV_TOL after N_ITER iterations), A6 is reported as not runnable rather
than improvising another inverse.

Protocol matches t9_attribution.py exactly: same conditions C1,C2,C4,C5,C7,C12,
p_other = 0.3, dev seeds 0-2, first 256 post-change transitions for fitting,
2,000 fresh scoring transitions, hypotheses HL/HP/HLP + H0.  H0 and HP are
family-independent (identity lens), so they are computed once per (seed,
condition) and shared across variants; only HL and HLP differ per variant.

Diagnostic only: the default pipeline (lens.py, hypotheses.py, config) and
every scientific setting are untouched.
"""
import argparse
import json
import math
import os
import time

import torch

torch.set_num_threads(1)

from a08_oll import config, encoder, hypotheses, ledger, lens, render, world
from a08_oll.t9_attribution import CONDITIONS, GATED, P_OTHER, SEEDS, sample_stream

N_ITER = 50          # fixed-point iterations for the A6 inverse
CONV_TOL = 1e-3      # max |L(x) - y| below which the A6 inverse "converged"

VARIANTS = {
    "a5_r2": {"kind": "affine", "r": 2},
    "a5_r32": {"kind": "affine", "r": 32},
    "a5_r64": {"kind": "fullrank"},
    "a6": {"kind": "nonlinear"},
}

SMOKE_OVERRIDES = {
    "ledger": {"source_n": 4000, "holdout_n": 400, "N0": 256, "N_max": 384,
               "bw_query": 50},
    "lens": {"steps_cold": 5, "steps_warm": 5},
}


# --------------------------------------------------------------------------- #
# A5 r=64 full rank: L(z) = z + P z + b, A = I + P (P free, Q = I fixed).
# Reuses lens.apply_A_inverse / lens.raw_nll / lens.fit_lens unchanged, because
# those only touch lens.r, lens.Q, lens.P and lens(z).
# --------------------------------------------------------------------------- #
class FullRankLens(torch.nn.Module):
    def __init__(self, D=64, det_floor=1e-6):
        super().__init__()
        self.D = D
        self.r = D
        self.det_floor = float(det_floor)
        self.P = torch.nn.Parameter(torch.zeros(D, D))
        self.b = torch.nn.Parameter(torch.zeros(D))
        self.register_buffer("Q", torch.eye(D))

    def forward(self, z):
        return z + (z @ self.Q) @ self.P.T + self.b

    def jacobian(self):
        M = torch.eye(self.r, dtype=self.Q.dtype, device=self.Q.device) + self.Q.T @ self.P
        det = torch.linalg.det(M)
        return det, torch.log(torch.abs(det))

    @property
    def detJ(self):
        return self.jacobian()[0]


# --------------------------------------------------------------------------- #
# A6 nonlinear: L(z) = z + MLP(z), MLP: D -> 64 -> D, zero-initialised output.
# --------------------------------------------------------------------------- #
class NonlinearLens(torch.nn.Module):
    def __init__(self, D=64, hidden=64, generator=None):
        super().__init__()
        self.D = D
        self.hidden = hidden
        self.net = torch.nn.Sequential(
            torch.nn.Linear(D, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, D),
        )
        if generator is not None:
            bound = 1.0 / math.sqrt(D)
            with torch.no_grad():
                self.net[0].weight.copy_(
                    torch.empty(hidden, D).uniform_(-bound, bound, generator=generator))
                self.net[0].bias.copy_(
                    torch.empty(hidden).uniform_(-bound, bound, generator=generator))
        with torch.no_grad():
            self.net[2].weight.zero_()
            self.net[2].bias.zero_()

    def forward(self, z):
        return z + self.net(z)

    def inverse(self, y, n_iter=N_ITER):
        """x = L^-1(y) via the fixed-point iteration x <- y - MLP(x), x_0 = y."""
        x = y
        for _ in range(n_iter):
            x = y - self.net(x)
        return x

    def inverse_residual(self, y, n_iter=N_ITER):
        """Detached: run the fixed point, return max |L(x) - y| (equation residual)."""
        with torch.no_grad():
            x = y
            for _ in range(n_iter):
                x = y - self.net(x)
            return (x + self.net(x) - y).abs().max().item()


def raw_nll_nonlinear(l, led, z, a, zp, n_iter=N_ITER):
    """V1 raw NLL for the nonlinear lens.  zhat' = L^-1(L(z) + delta_hat)."""
    u = l(z)
    delta = led.predict(u, a)
    zhat = l.inverse(u + delta, n_iter)
    sigma2 = lens.raw_covariance(led, u)
    resid2 = (zp - zhat) ** 2
    per_dim = math.log(2.0 * math.pi) + torch.log(sigma2) + resid2 / sigma2
    return 0.5 * per_dim.sum(-1)


def fit_lens_nonlinear(led, l, z, a, zp, steps=300, lr=3e-3, lambda_theta=1e-4,
                       n_iter=N_ITER):
    """Dynamics-anchored fit for the nonlinear lens (same objective/lambda/lr/steps
    as lens.fit_lens; V1, no log-det).  Returns ``None`` if the loss diverges."""
    opt = torch.optim.Adam(l.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        nll = raw_nll_nonlinear(l, led, z, a, zp, n_iter)
        loss = nll.mean()
        reg = torch.stack([(p ** 2).sum() for p in l.parameters()]).sum()
        loss = loss + lambda_theta * reg
        if not torch.isfinite(loss):
            return None
        loss.backward()
        opt.step()
    return l


def a6_residual(l, led, z, a, zp, n_iter=N_ITER):
    u = l(z)
    delta = led.predict(u, a)
    return l.inverse_residual(u + delta, n_iter)


# --------------------------------------------------------------------------- #
# Variant construction / fit / scoring
# --------------------------------------------------------------------------- #
def make_lens(variant, cfg, seed, role):
    """Fresh identity-initialised lens for ``role`` in {'hl', 'hlp'}.

    Generator seeds follow the t9 convention (seed*100 + 1 for HL, +2 for HLP).
    """
    D = cfg["ledger"]["D"]
    gen = torch.Generator().manual_seed(seed * 100 + (1 if role == "hl" else 2))
    kind = variant["kind"]
    if kind == "affine":
        return lens.Lens(D=D, r=variant["r"], generator=gen,
                         Q_std=cfg["lens"]["Q_std"], det_floor=cfg["lens"]["det_floor"])
    if kind == "fullrank":
        return FullRankLens(D=D, det_floor=cfg["lens"]["det_floor"])
    if kind == "nonlinear":
        return NonlinearLens(D=D, hidden=64, generator=gen)
    raise ValueError(kind)


def fit_hl_variant(variant, source, z, a, zp, cfg, seed, n_iter=N_ITER):
    l = make_lens(variant, cfg, seed, "hl")
    if variant["kind"] == "nonlinear":
        l = fit_lens_nonlinear(source, l, z, a, zp,
                               steps=cfg["lens"]["steps_cold"], lr=cfg["lens"]["lr"],
                               lambda_theta=cfg["lens"]["lambda_theta"], n_iter=n_iter)
    else:
        l = lens.fit_lens(source, l, z, a, zp,
                          steps=cfg["lens"]["steps_cold"], lr=cfg["lens"]["lr"],
                          lambda_theta=cfg["lens"]["lambda_theta"])
    return l, source


def fit_hlp_variant(variant, source, z, a, zp, cfg, seed, selective=False, n_iter=N_ITER):
    l = make_lens(variant, cfg, seed, "hlp")
    if variant["kind"] == "nonlinear":
        l = fit_lens_nonlinear(source, l, z, a, zp,
                               steps=cfg["lens"]["steps_cold"], lr=cfg["lens"]["lr"],
                               lambda_theta=cfg["lens"]["lambda_theta"], n_iter=n_iter)
    else:
        l = lens.fit_lens(source, l, z, a, zp,
                          steps=cfg["lens"]["steps_cold"], lr=cfg["lens"]["lr"],
                          lambda_theta=cfg["lens"]["lambda_theta"])
    led, S, grown = hypotheses.fit_hp(source, z, a, zp, cfg, l=l, selective=selective)
    return l, led, S, grown


def score(l, led, z_score, a_score, zp_score, changed, nonlinear, n_iter=N_ITER):
    with torch.no_grad():
        if nonlinear:
            nll = raw_nll_nonlinear(l, led, z_score, a_score, zp_score, n_iter)
        else:
            nll = lens.raw_nll(l, led, z_score, a_score, zp_score)
    return {"mixed": float(nll.mean()),
            "changed": float(nll[changed].mean()),
            "unchanged": float(nll[~changed].mean())}


def run_seed(cfg, seed, p_other, selective, variants, n_iter=N_ITER):
    """Replicates t9_attribution.run_seed, replacing HL/HLP lens families."""
    t0 = time.time()
    c = dict(cfg)
    c["seed"] = seed
    renderer = render.Renderer(c["seed"], D=c["render"]["D"],
                               chanperm_frac=c["render"]["chanperm_frac"])
    enc = encoder.Encoder(c["seed"], D=c["encoder"]["D"])
    source = ledger.build_source_ledger(c, renderer, enc)

    g_buf = torch.Generator().manual_seed(config.stream_seed(c, "test_extra"))
    g_score = torch.Generator().manual_seed(config.stream_seed(c, "test_extra") + 1)

    rows_by_variant = {vid: [] for vid in variants}
    for (cond, cctx, dctx, gt) in CONDITIONS:
        z_buf, a_buf, zp_buf, _ = sample_stream(256, c, renderer, enc, cctx, dctx,
                                                p_other, g_buf)
        z_score, a_score, zp_score, changed = sample_stream(2000, c, renderer, enc,
                                                            cctx, dctx, p_other, g_score)

        identity = hypotheses.new_lens(
            c, generator=torch.Generator().manual_seed(seed * 100 + 0))
        hp_led, _, _ = hypotheses.fit_hp(
            source, z_buf, a_buf, zp_buf, c,
            selective=selective,
            generator=torch.Generator().manual_seed(seed * 100 + 3))

        # H0 and HP are family-independent (identity lens); shared across variants.
        h0 = score(identity, source, z_score, a_score, zp_score, changed, nonlinear=False)
        hp = score(identity, hp_led, z_score, a_score, zp_score, changed, nonlinear=False)

        for vid, variant in variants.items():
            nonlinear = variant["kind"] == "nonlinear"
            row = {"condition": cond, "ground_truth": gt, "seed": seed,
                   "H0": h0, "HP": hp}

            hl_l, _ = fit_hl_variant(variant, source, z_buf, a_buf, zp_buf, c, seed,
                                     n_iter=n_iter)
            hlp_l, hlp_led, _, _ = fit_hlp_variant(variant, source, z_buf, a_buf, zp_buf,
                                                   c, seed, selective=selective, n_iter=n_iter)

            row["HL"] = score(hl_l, source, z_score, a_score, zp_score, changed,
                              nonlinear, n_iter)
            row["HLP"] = score(hlp_l, hlp_led, z_score, a_score, zp_score, changed,
                               nonlinear, n_iter)
            row["winner"] = min(("H0", "HL", "HP", "HLP"), key=lambda k: row[k]["mixed"])
            row["hl_leak_unchanged"] = row["HL"]["unchanged"] - row["H0"]["unchanged"]
            if nonlinear:
                row["a6_inverse_residual"] = max(
                    a6_residual(hl_l, source, z_score, a_score, zp_score, n_iter),
                    a6_residual(hlp_l, hlp_led, z_score, a_score, zp_score, n_iter))
            rows_by_variant[vid].append(row)

    return rows_by_variant, time.time() - t0


def compute_gate(rows):
    gate = {}
    for cond in GATED:
        rs = [r for r in rows if r["condition"] == cond]
        gt = rs[0]["ground_truth"]
        winners = [r["winner"] for r in sorted(rs, key=lambda r: r["seed"])]
        wins = sum(1 for w in winners if w == gt)
        gate[cond] = {"ground_truth": gt, "seed_winners": winners,
                      "wins": wins, "pass": wins >= 2}
    return gate


def write_md(path, vid, rows, gate, meta):
    lines = []
    lines.append(f"# T9 attribution feasibility — {vid} (diagnostic, dev seeds)")
    lines.append("")
    lines.append(f"- variant = {vid}; kind = {meta['kind']}; p_other = {P_OTHER}; "
                 f"seeds = {SEEDS}; selective (V7) = {meta['selective']}")
    lines.append(f"- lens parameters = {meta['n_params']}; wall time = {meta['wall_s']:.1f} s")
    if vid == "a6":
        lines.append(f"- A6 inverse: fixed-point iteration x <- y - MLP(x), {N_ITER} iters; "
                     f"max |L(x)-y| over scoring data = {meta['a6_residual']:.3e}; "
                     f"runnable = {meta['a6_runnable']}")
    lines.append("")
    lines.append("## Gate summary (C4, C5, C7, C12)")
    lines.append("")
    lines.append("| condition | ground truth | winners (seed 0/1/2) | wins | pass |")
    lines.append("|---|---|---|---|---|")
    for cond in sorted(gate):
        g = gate[cond]
        lines.append(f"| {cond} | {g['ground_truth']} | {' / '.join(g['seed_winners'])} "
                     f"| {g['wins']}/3 | {g['pass']} |")
    lines.append("")
    lines.append("## Detailed raw NLL (V1)")
    lines.append("")
    lines.append("| condition | seed | hyp | NLL mixed | NLL changed (P) | NLL unchanged (U) |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        for name in ["H0", "HL", "HP", "HLP"]:
            h = r[name]
            mark = " **WIN**" if r["winner"] == name else ""
            lines.append(f"| {r['condition']} | {r['seed']} | {name} | "
                         f"{h['mixed']:.4f} | {h['changed']:.4f} | {h['unchanged']:.4f} |{mark}")
    lines.append("")
    lines.append("## HL unchanged-region leak (HL - H0 unchanged NLL, nats)")
    lines.append("")
    lines.append("| condition | seed | H0 unchanged | HL unchanged | leak (HL - H0) |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['condition']} | {r['seed']} | "
                     f"{r['H0']['unchanged']:.4f} | {r['HL']['unchanged']:.4f} | "
                     f"{r['hl_leak_unchanged']:+.4f} |")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="a5_r2,a5_r32,a5_r64,a6",
                    help="comma-separated variant ids")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--selective", action="store_true", help="enable V7 selectivity")
    ap.add_argument("--workers", type=int, default=1, help="parallel seeds")
    ap.add_argument("--smoke", action="store_true", help="tiny data / few steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    variants = {vid: VARIANTS[vid] for vid in args.variants.split(",")}
    seeds = [int(s) for s in args.seeds.split(",")]
    n_iter = 5 if args.smoke else N_ITER

    cfg = config.load_config(overrides=SMOKE_OVERRIDES if args.smoke else None)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    if args.workers <= 1:
        results = {s: run_seed(cfg, s, P_OTHER, args.selective, variants, n_iter)
                   for s in seeds}
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seed, cfg, s, P_OTHER, args.selective, variants, n_iter)
                    for s in seeds]
            results = {s: f.result() for s, f in zip(seeds, futs)}
    wall_s = time.time() - t0

    # param counts (from a freshly constructed lens, seed-independent for count)
    n_params = {vid: sum(p.numel() for p in make_lens(v, cfg, 0, "hl").parameters())
                for vid, v in variants.items()}

    for vid in variants:
        rows = []
        seed_wall = 0.0
        for s in seeds:
            seed_rows, sw = results[s]
            rows.extend(seed_rows[vid])
            seed_wall += sw
        gate = compute_gate(rows)
        meta = {"kind": variants[vid]["kind"], "selective": args.selective,
                "n_params": n_params[vid], "wall_s": wall_s, "seed_wall_s": seed_wall}
        if vid == "a6":
            resid = max((r["a6_inverse_residual"] for r in rows), default=0.0)
            meta["a6_residual"] = resid
            meta["a6_runnable"] = resid < CONV_TOL
        jpath = os.path.join(out_dir, f"t9_{vid}.json")
        mpath = os.path.join(out_dir, f"t9_{vid}.md")
        with open(jpath, "w") as f:
            json.dump({"variant": vid, "p_other": P_OTHER, "seeds": seeds,
                       "selective": args.selective, "n_params": meta["n_params"],
                       "wall_s": wall_s, "rows": rows, "gate": gate,
                       "a6": ({"residual": meta.get("a6_residual"),
                               "runnable": meta.get("a6_runnable")}
                              if vid == "a6" else None)}, f, indent=2)
        write_md(mpath, vid, rows, gate, meta)
        print(f"{vid}: params={meta['n_params']} wall={wall_s:.1f}s")
        for cond in sorted(gate):
            g = gate[cond]
            print(f"  {cond}: GT={g['ground_truth']} winners={g['seed_winners']} "
                  f"pass={g['pass']}")
        if vid == "a6":
            print(f"  A6 max inverse residual = {meta['a6_residual']:.3e} "
                  f"(runnable = {meta['a6_runnable']})")
        print(f"  wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
