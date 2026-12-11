"""T9 (V5): attribution feasibility before batch 2 (dev seeds only).

Conditions C1, C2, C4, C5, C7, C12 at p_other = 0.3, on dev seeds 0-2.
Fit HL, HP and HLP once on the first 256 post-change transitions; score the
raw V1 NLL on 2,000 fresh transitions with the same visitation mix, reported
mixed / changed (P) / unchanged (U).

Pass: the ground-truth family has the best mixed NLL in >= 2 of 3 seeds for
C4, C5, C7 and C12.  C1 and C2 are reported but do not gate.

``--selective`` enables the V7 page-release selectivity rule (off by default).
"""
import argparse
import json
import os

import torch

torch.set_num_threads(1)

from a08_oll import config, encoder, hypotheses, ledger, lens, render, world

CONDITIONS = [
    # (condition, appearance context c, dynamics context d, ground-truth family)
    ("C1", "base", "patch_reverse", "HP"),
    ("C2", "base", "patch_friction", "HP"),
    ("C4", "lighting", "base", "HL"),
    ("C5", "chanperm", "base", "HL"),
    ("C7", "lighting", "patch_reverse", "HLP"),
    ("C12", "base", "patch_current", "HP"),
]

GATED = {"C4", "C5", "C7", "C12"}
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


def run_seed(cfg, seed, p_other, selective, hlp_superset=False):
    c = dict(cfg)
    c["seed"] = seed
    renderer = render.Renderer(c["seed"], D=c["render"]["D"],
                               chanperm_frac=c["render"]["chanperm_frac"])
    enc = encoder.Encoder(c["seed"], D=c["encoder"]["D"])
    source = ledger.build_source_ledger(c, renderer, enc)

    g_buf = torch.Generator().manual_seed(config.stream_seed(c, "test_extra"))
    g_score = torch.Generator().manual_seed(config.stream_seed(c, "test_extra") + 1)

    rows = []
    for (cond, cctx, dctx, gt) in CONDITIONS:
        z_buf, a_buf, zp_buf, _ = sample_stream(256, c, renderer, enc, cctx, dctx,
                                                p_other, g_buf)
        z_score, a_score, zp_score, changed = sample_stream(2000, c, renderer, enc,
                                                            cctx, dctx, p_other, g_score)

        identity = hypotheses.new_lens(
            c, generator=torch.Generator().manual_seed(seed * 100 + 0))
        hl_lens, _ = hypotheses.fit_hl(
            source, z_buf, a_buf, zp_buf, c,
            generator=torch.Generator().manual_seed(seed * 100 + 1))
        hp_led, _, _ = hypotheses.fit_hp(
            source, z_buf, a_buf, zp_buf, c,
            selective=selective,
            generator=torch.Generator().manual_seed(seed * 100 + 3))
        hlp_lens, hlp_led, _, _ = hypotheses.fit_hlp(
            source, z_buf, a_buf, zp_buf, c,
            selective=selective, hlp_superset=hlp_superset,
            generator=torch.Generator().manual_seed(seed * 100 + 2))

        hyps = {
            "H0": (identity, source),
            "HL": (hl_lens, source),
            "HP": (identity, hp_led),
            "HLP": (hlp_lens, hlp_led),
        }
        row = {"condition": cond, "ground_truth": gt, "seed": seed}
        with torch.no_grad():
            for name, (l, led) in hyps.items():
                nll = lens.raw_nll(l, led, z_score, a_score, zp_score)
                row[name] = {
                    "mixed": float(nll.mean()),
                    "changed": float(nll[changed].mean()),
                    "unchanged": float(nll[~changed].mean()),
                }
        row["winner"] = min(hyps, key=lambda k: row[k]["mixed"])
        rows.append(row)
    return rows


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


def write_md(path, rows, gate, selective, hlp_superset=False):
    lines = []
    lines.append("# T9 attribution feasibility (V5)")
    lines.append("")
    lines.append(f"- p_other = {P_OTHER}; seeds = {SEEDS}; selective (V7) = {selective}")
    lines.append(f"- hlp_superset = {hlp_superset}"
                 f"{' (HLP column = HLP*)' if hlp_superset else ''}")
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
            label = "HLP*" if (hlp_superset and name == "HLP") else name
            lines.append(f"| {r['condition']} | {r['seed']} | {label} | "
                         f"{h['mixed']:.4f} | {h['changed']:.4f} | {h['unchanged']:.4f} |{mark}")
    lines.append("")
    lines.append("## Physics-conditions page-leakage diagnostic (HP vs H0 unchanged NLL)")
    lines.append("")
    lines.append("| condition | seed | HP unchanged | H0 unchanged | leakage (HP - H0) |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        if r["condition"] in ("C1", "C2", "C12"):
            leak = r["HP"]["unchanged"] - r["H0"]["unchanged"]
            lines.append(f"| {r['condition']} | {r['seed']} | "
                         f"{r['HP']['unchanged']:.4f} | {r['H0']['unchanged']:.4f} | {leak:+.4f} |")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selective", action="store_true", help="enable V7 selectivity")
    ap.add_argument("--hlp-superset", action="store_true",
                    help="HLP* = min training-buffer NLL over {HP, HLP}")
    ap.add_argument("--out", default=None, help="output directory (default a08_oll/results)")
    args = ap.parse_args()

    cfg = config.load_config()
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for seed in SEEDS:
        rows.extend(run_seed(cfg, seed, P_OTHER, args.selective, args.hlp_superset))

    gate = compute_gate(rows)
    suffix = ""
    if args.selective:
        suffix += "_v7"
    if args.hlp_superset:
        suffix += "_hlpsuper"
    jpath = os.path.join(out_dir, f"t9{suffix}.json")
    mpath = os.path.join(out_dir, f"t9{suffix}.md")

    with open(jpath, "w") as f:
        json.dump({"p_other": P_OTHER, "seeds": SEEDS, "selective": args.selective,
                   "hlp_superset": args.hlp_superset,
                   "rows": rows, "gate": gate}, f, indent=2)
    write_md(mpath, rows, gate, args.selective, args.hlp_superset)

    # console summary
    print(f"selective (V7) = {args.selective}")
    print(f"hlp_superset = {args.hlp_superset}")
    for cond in sorted(gate):
        g = gate[cond]
        print(f"  {cond}: GT={g['ground_truth']} winners={g['seed_winners']} "
              f"pass={g['pass']}")
    for cond in ("C1", "C2"):
        rs = [r for r in rows if r["condition"] == cond]
        for r in rs:
            leak = r["HP"]["unchanged"] - r["H0"]["unchanged"]
            print(f"  {cond} seed {r['seed']}: winner={r['winner']} "
                  f"(report-only) HP-vs-H0 unchanged leak {leak:+.4f}")
    print(f"wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
