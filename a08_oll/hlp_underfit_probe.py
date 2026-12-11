"""Probe (spec v1.1, no behaviour change): is HLP under-fitted relative to HP?

For C5, C7, C12 at p_other = 0.3, rank 8, dev seeds 0-2, fit HP and HLP on the
same 256-transition buffer and report, under each fitted model:
  - mean TRAINING NLL on the buffer;
  - held-out NLL (2,000 fresh transitions, mixed / changed / unchanged);
  - |S| (released centres) and number of grown centres for HP and HLP;
  - lens det J and mean familiarity weight w(u) for HLP.

The verdict (whether HLP's training NLL is worse than HP's) drives whether the
``hlp_superset`` variant (Step 2) is exercised.  This script changes nothing:
it only fits and scores the existing hypotheses.
"""
import argparse
import json
import os

import torch

torch.set_num_threads(1)

from a08_oll import config, encoder, hypotheses, ledger, lens, render, world

CONDITIONS = [
    # (condition, appearance context c, dynamics context d, ground-truth family)
    ("C5", "chanperm", "base", "HL"),
    ("C7", "lighting", "patch_reverse", "HLP"),
    ("C12", "base", "patch_current", "HP"),
]

P_OTHER = 0.3
SEEDS = [0, 1, 2]


def _sample_U(n, generator):
    """Uniform states over the complement of P (rejection sampling)."""
    if n == 0:
        return torch.zeros(0, 2, dtype=torch.float32)
    out = []
    remaining = n
    while remaining > 0:
        cand = world.sample_states(remaining, generator)
        keep = ~world.in_patch(cand)
        out.append(cand[keep])
        remaining -= int(keep.sum())
    return torch.cat(out, dim=0)[:n]


def sample_stream(n, cfg, renderer, enc, c, d, p_other, generator):
    """n transitions with visitation mix (P w.p. 1-p_other, else U)."""
    s = torch.zeros(n, 2, dtype=torch.float32)
    inP = torch.rand(n, generator=generator) < (1.0 - p_other)
    n_p = int(inP.sum())
    s[inP] = world.sample_patch(n_p, generator)
    s[~inP] = _sample_U(n - n_p, generator)
    a = world.sample_actions(n, generator)
    sp = world.step(s, a, d, generator=generator, sigma_s=cfg["world"]["sigma_s"],
                    world=cfg["world"]["flow"], g=cfg["world"]["g"],
                    amp=cfg["world"]["flow_amp"], patch_push=cfg["world"]["patch_push"])
    z = enc(renderer(s, c))
    zp = enc(renderer(sp, c))
    return z, a, zp, world.in_patch(s)


def _nll(l, led, z, a, zp):
    with torch.no_grad():
        nll = lens.raw_nll(l, led, z, a, zp)
    return float(nll.mean())


def run_seed(cfg, seed):
    c = dict(cfg)
    c["seed"] = seed
    renderer = render.Renderer(c["seed"], D=c["render"]["D"],
                               chanperm_frac=c["render"]["chanperm_frac"])
    enc = encoder.Encoder(c["seed"], D=c["encoder"]["D"])
    source = ledger.build_source_ledger(c, renderer, enc)

    g_buf = torch.Generator().manual_seed(config.stream_seed(c, "test_extra"))
    g_score = torch.Generator().manual_seed(config.stream_seed(c, "test_extra") + 1)

    identity = hypotheses.new_lens(c, generator=torch.Generator().manual_seed(seed * 100 + 0))

    rows = []
    for (cond, cctx, dctx, gt) in CONDITIONS:
        z_buf, a_buf, zp_buf, _ = sample_stream(256, c, renderer, enc, cctx, dctx,
                                                P_OTHER, g_buf)
        z_score, a_score, zp_score, changed = sample_stream(2000, c, renderer, enc,
                                                            cctx, dctx, P_OTHER, g_score)

        hp_led, S_hp, grown_hp = hypotheses.fit_hp(
            source, z_buf, a_buf, zp_buf, c,
            generator=torch.Generator().manual_seed(seed * 100 + 3))
        hlp_lens, hlp_led, S_hlp, grown_hlp = hypotheses.fit_hlp(
            source, z_buf, a_buf, zp_buf, c,
            generator=torch.Generator().manual_seed(seed * 100 + 2))

        with torch.no_grad():
            hp_nll = lens.raw_nll(identity, hp_led, z_buf, a_buf, zp_buf)
            hlp_nll = lens.raw_nll(hlp_lens, hlp_led, z_buf, a_buf, zp_buf)
            hp_ho = lens.raw_nll(identity, hp_led, z_score, a_score, zp_score)
            hlp_ho = lens.raw_nll(hlp_lens, hlp_led, z_score, a_score, zp_score)

        detJ = float(hlp_lens.detJ.item())
        w_mean = float(hlp_led.familiarity(hlp_lens(z_buf)).mean().item())

        row = {
            "condition": cond,
            "ground_truth": gt,
            "seed": seed,
            "HP": {
                "train_nll": float(hp_nll.mean()),
                "holdout": {
                    "mixed": float(hp_ho.mean()),
                    "changed": float(hp_ho[changed].mean()),
                    "unchanged": float(hp_ho[~changed].mean()),
                },
                "n_released": int(len(S_hp)),
                "n_grown": int(grown_hp.numel()),
            },
            "HLP": {
                "train_nll": float(hlp_nll.mean()),
                "holdout": {
                    "mixed": float(hlp_ho.mean()),
                    "changed": float(hlp_ho[changed].mean()),
                    "unchanged": float(hlp_ho[~changed].mean()),
                },
                "n_released": int(len(S_hlp)),
                "n_grown": int(grown_hlp.numel()),
                "detJ": detJ,
                "w_mean": w_mean,
            },
            "hlp_train_worse": bool(float(hlp_nll.mean()) > float(hp_nll.mean())),
        }
        rows.append(row)
    return rows


def write_md(path, rows):
    lines = []
    lines.append("# HLP under-fit probe (spec v1.1, no behaviour change)")
    lines.append("")
    lines.append(f"- p_other = {P_OTHER}; seeds = {SEEDS}; rank r = 8; selective (V7) = False")
    lines.append("")
    lines.append("## Training NLL on the buffer (HP vs HLP) and HLP diagnostics")
    lines.append("")
    lines.append("| condition | seed | HP train NLL | HLP train NLL | HLP worse? | "
                 "HP \\|S\\| | HP grown | HLP \\|S\\| | HLP grown | HLP det J | HLP mean w(u) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        hp, hlp = r["HP"], r["HLP"]
        lines.append(f"| {r['condition']} | {r['seed']} | {hp['train_nll']:.4f} | "
                     f"{hlp['train_nll']:.4f} | {r['hlp_train_worse']} | "
                     f"{hp['n_released']} | {hp['n_grown']} | "
                     f"{hlp['n_released']} | {hlp['n_grown']} | "
                     f"{hlp['detJ']:.4f} | {hlp['w_mean']:.4f} |")
    lines.append("")
    lines.append("## Held-out NLL (2,000 fresh, mixed / changed / unchanged)")
    lines.append("")
    lines.append("| condition | seed | HP mixed | HP changed | HP unchanged | "
                 "HLP mixed | HLP changed | HLP unchanged |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        hp, hlp = r["HP"]["holdout"], r["HLP"]["holdout"]
        lines.append(f"| {r['condition']} | {r['seed']} | "
                     f"{hp['mixed']:.4f} | {hp['changed']:.4f} | {hp['unchanged']:.4f} | "
                     f"{hlp['mixed']:.4f} | {hlp['changed']:.4f} | {hlp['unchanged']:.4f} |")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output directory (default a08_oll/results)")
    args = ap.parse_args()

    cfg = config.load_config()
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for seed in SEEDS:
        rows.extend(run_seed(cfg, seed))

    jpath = os.path.join(out_dir, "t9_hlp_probe.json")
    mpath = os.path.join(out_dir, "t9_hlp_probe.md")
    with open(jpath, "w") as f:
        json.dump({"p_other": P_OTHER, "seeds": SEEDS, "rows": rows}, f, indent=2)
    write_md(mpath, rows)

    # console summary
    print(f"{'cond':4s} {'seed':4s} {'HP train':>9s} {'HLP train':>9s} {'HLP worse':>9s} "
          f"{'HP|S|':>5s} {'HPgrw':>5s} {'HLP|S|':>6s} {'HLPgrw':>6s} {'detJ':>8s} {'w_mean':>7s}")
    for r in rows:
        hp, hlp = r["HP"], r["HLP"]
        print(f"{r['condition']:4s} {r['seed']:<4d} {hp['train_nll']:9.4f} {hlp['train_nll']:9.4f} "
              f"{str(r['hlp_train_worse']):>9s} {hp['n_released']:5d} {hp['n_grown']:5d} "
              f"{hlp['n_released']:6d} {hlp['n_grown']:6d} {hlp['detJ']:8.4f} {hlp['w_mean']:7.4f}")
    n_worse = sum(1 for r in rows if r["hlp_train_worse"])
    print(f"HLP train NLL worse than HP in {n_worse}/{len(rows)} (cond, seed) cases")
    print(f"wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
