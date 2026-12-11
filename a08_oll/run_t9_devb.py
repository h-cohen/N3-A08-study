"""Parallel driver for the T9 dev-B validation (spec v1.2 W3).

Runs dev-B seeds 3, 4, 5 through the default T9 pipeline (rank 8, no
hlp_superset, no --selective) in a process pool (one core each, per AGENTS.md
"parallelise across runs, not within them"), then writes
``results/t9_devB.{json,md}``.  Reuses ``t9_attribution``'s ``run_seed`` so the
per-seed numbers are identical to a sequential run of
``t9_attribution`` for those seeds.

The W3 gate itself (accepted-set check, W1) and the W2 confusion table are
computed in ``t9_gate_v12.py`` from ``t9.json`` (seeds 0-2) and this file
(seeds 3-5).
"""
import argparse
import json
import os
from multiprocessing import Pool

import torch

torch.set_num_threads(1)

from a08_oll import config, t9_attribution

DEV_B_SEEDS = [3, 4, 5]


def _worker(seed):
    cfg = config.load_config()
    return t9_attribution.run_seed(cfg, seed, t9_attribution.P_OTHER,
                                   selective=False, hlp_superset=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="output directory (default a08_oll/results)")
    args = ap.parse_args()

    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "results")
    os.makedirs(out_dir, exist_ok=True)

    with Pool(len(DEV_B_SEEDS)) as pool:
        per_seed = pool.map(_worker, DEV_B_SEEDS)
    rows = [r for rs in per_seed for r in rs]

    jpath = os.path.join(out_dir, "t9_devB.json")
    mpath = os.path.join(out_dir, "t9_devB.md")
    with open(jpath, "w") as f:
        json.dump({"p_other": t9_attribution.P_OTHER, "seeds": DEV_B_SEEDS,
                   "selective": False, "hlp_superset": False,
                   "rows": rows}, f, indent=2)
    write_md(mpath, rows)

    print(f"dev-B seeds = {DEV_B_SEEDS}")
    for cond in ("C1", "C2", "C4", "C5", "C7", "C12"):
        rs = [r for r in rows if r["condition"] == cond]
        wins = [r["winner"] for r in sorted(rs, key=lambda r: r["seed"])]
        print(f"  {cond}: winners={wins}")
    print(f"wrote {jpath} and {mpath}")


def _winner(row):
    """Winner among {HL, HP, HLP} (H0 excluded) by mixed NLL."""
    return min(("HL", "HP", "HLP"), key=lambda h: row[h]["mixed"])


def write_md(path, rows):
    """dev-B markdown: accepted-set (W1) aware, winner among HL/HP/HLP."""
    accepted = {"C4": ["HL"], "C5": ["HP", "HLP"],
                "C7": ["HP", "HLP"], "C12": ["HP", "HLP"]}
    lines = []
    lines.append("# T9 dev-B attribution feasibility (spec v1.2 W3 validation)")
    lines.append("")
    lines.append(f"- p_other = {t9_attribution.P_OTHER}; seeds = {DEV_B_SEEDS}; "
                 "selective (V7) = False; hlp_superset = False; rank r = 8")
    lines.append("- winner = best mixed-visitation raw V1 NLL among {HL, HP, HLP} "
                 "(H0 excluded)")
    lines.append("")
    lines.append("## Winners and accepted-set check (W1)")
    lines.append("")
    lines.append("| condition | winners (seed 3/4/5) | accepted set | wins | W3 pass |")
    lines.append("|---|---|---|---|---|")
    for cond in ("C4", "C5", "C7", "C12"):
        rs = [r for r in rows if r["condition"] == cond]
        wins = [_winner(r) for r in sorted(rs, key=lambda r: r["seed"])]
        acc = accepted[cond]
        n = sum(1 for w in wins if w in acc)
        lines.append(f"| {cond} | {' / '.join(wins)} | {acc} | "
                     f"{n}/3 | {n >= 2} |")
    lines.append("")
    lines.append("## Detailed raw NLL (V1)")
    lines.append("")
    lines.append("| condition | seed | hyp | NLL mixed | NLL changed (P) | NLL unchanged (U) |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        win = _winner(r)
        for name in ["H0", "HL", "HP", "HLP"]:
            h = r[name]
            mark = " **WIN**" if win == name else ""
            lines.append(f"| {r['condition']} | {r['seed']} | {name} | "
                         f"{h['mixed']:.4f} | {h['changed']:.4f} | {h['unchanged']:.4f} |{mark}")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
