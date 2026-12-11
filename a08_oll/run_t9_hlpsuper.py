"""Parallel driver for the T9 rerun with ``hlp_superset`` on (Step 2).

Runs the three dev seeds in a process pool (one core each, per AGENTS.md
"parallelise across runs, not within them"), then writes
``results/t9_hlpsuper.{json,md}``.  Reuses ``t9_attribution``'s ``run_seed`` /
``compute_gate`` / ``write_md``, so the per-seed numbers are identical to the
sequential ``python -m a08_oll.t9_attribution --hlp-superset`` run.
"""
import argparse
import json
import os
from multiprocessing import Pool

import torch

torch.set_num_threads(1)

from a08_oll import config, t9_attribution


def _worker(seed):
    cfg = config.load_config()
    return t9_attribution.run_seed(cfg, seed, t9_attribution.P_OTHER,
                                   selective=False, hlp_superset=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="output directory (default a08_oll/results)")
    args = ap.parse_args()

    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "results")
    os.makedirs(out_dir, exist_ok=True)

    seeds = list(t9_attribution.SEEDS)
    with Pool(len(seeds)) as pool:
        per_seed = pool.map(_worker, seeds)
    rows = [r for rs in per_seed for r in rs]

    gate = t9_attribution.compute_gate(rows)
    jpath = os.path.join(out_dir, "t9_hlpsuper.json")
    mpath = os.path.join(out_dir, "t9_hlpsuper.md")
    with open(jpath, "w") as f:
        json.dump({"p_other": t9_attribution.P_OTHER, "seeds": seeds,
                   "selective": False, "hlp_superset": True,
                   "rows": rows, "gate": gate}, f, indent=2)
    t9_attribution.write_md(mpath, rows, gate, selective=False, hlp_superset=True)

    print("hlp_superset = True")
    for cond in sorted(gate):
        g = gate[cond]
        print(f"  {cond}: GT={g['ground_truth']} winners={g['seed_winners']} "
              f"pass={g['pass']}")
    for cond in ("C1", "C2"):
        rs = [r for r in rows if r["condition"] == cond]
        for r in rs:
            leak = r["HP"]["unchanged"] - r["H0"]["unchanged"]
            print(f"  {cond} seed {r['seed']}: winner={r['winner']} "
                  f"HP-vs-H0 unchanged leak {leak:+.4f}")
    print(f"wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
