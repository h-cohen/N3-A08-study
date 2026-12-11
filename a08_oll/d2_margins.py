"""D2 (Amendment v1.3): re-express T9 winner-to-runner-up margins.

Establishes the units of the stored T9 NLL, then computes per-condition, per-seed
winner / runner-up margins as mean nats per transition and as totals over the
2,000 scoring transitions, plus n10 = ceil(10 / gap_per_transition) -- the number
of transitions after which a *constant* per-transition gap would reach the
commit margin Delta = 10 nats.

Inputs (no T9 rerun):
  a08_oll/results/t9.json      (dev seeds 0-2)
  a08_oll/results/t9_devB.json (dev seeds 3-5)

Winners are chosen among {HL, HP, HLP}; H0 is excluded (it is always dominated).
"""
import argparse
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

CONDITIONS = ["C1", "C2", "C4", "C5", "C7", "C12"]
HYPS = ["HL", "HP", "HLP"]
N_TRANSITIONS = 2000
DELTA = 10.0
TIE_THRESHOLD = 0.01  # nats per transition

# W1 accepted committed families (Amendment v1.2). None = report-only.
ACCEPTED = {
    "C4": ["HL"],
    "C5": ["HP", "HLP"],
    "C7": ["HP", "HLP"],
    "C12": ["HP", "HLP"],
}

# Strict v1.1 ground-truth labels (Amendment v1.3 D3).
STRICT = {"C5": "HL", "C7": "HLP", "C12": "HP"}

UNITS = {
    "aggregation": "mean over the 2,000 scoring transitions",
    "dimensions": "summed over D=64 dimensions",
    "per_transition_value": "negative log-density of one transition (summed over D=64)",
    "t9_attribution_line": "t9_attribution.py:111  float(nll.mean()) -> mean over batch",
    "lens_line": "lens.py:88-99  raw_nll returns per-transition tensor (B,); "
                  "0.5 * per_dim.sum(-1) -> summed over D=64",
    "conclusion": "stored 'mixed' NLL is a per-transition MEAN (over 2,000 transitions), "
                  "each transition summed over D=64 dimensions",
}


def load_rows():
    rows = []
    for fn in ("t9.json", "t9_devB.json"):
        with open(os.path.join(RESULTS, fn)) as f:
            rows.extend(json.load(f)["rows"])
    return rows


def nll_mixed(row, hyp):
    return row[hyp]["mixed"]


def gap_entries(row, winner, other):
    g = nll_mixed(row, other) - nll_mixed(row, winner)
    return {
        "gap_per_transition": g,
        "gap_total": g * N_TRANSITIONS,
        "n10": math.ceil(DELTA / g) if g > 0 else None,
    }


def analyze(rows):
    conds = {}
    for cond in CONDITIONS:
        rs = sorted((r for r in rows if r["condition"] == cond),
                    key=lambda r: r["seed"])
        seeds = []
        for r in rs:
            ranked = sorted(HYPS, key=lambda h: nll_mixed(r, h))
            winner, runner_up = ranked[0], ranked[1]
            seeds.append({
                "seed": r["seed"],
                "winner": winner,
                "runner_up": runner_up,
                **gap_entries(r, winner, runner_up),
            })
        gaps = [s["gap_per_transition"] for s in seeds]
        median_gap = statistics.median(gaps)
        conds[cond] = {
            "seeds": seeds,
            "gap_per_transition": {"min": min(gaps),
                                   "median": median_gap,
                                   "max": max(gaps)},
            "n10_median": (math.ceil(DELTA / median_gap)
                           if median_gap > 0 else None),
            "effectively_tied": min(gaps) < TIE_THRESHOLD,
        }

        # winner vs best accepted-set member that is not the winner (C5/C7/C12)
        accepted = ACCEPTED.get(cond)
        if cond in STRICT and accepted and len(accepted) > 1:
            out = []
            for s in seeds:
                r = next(r for r in rs if r["seed"] == s["seed"])
                nonwinner = [h for h in accepted if h != s["winner"]]
                best = min(nonwinner, key=lambda h: nll_mixed(r, h))
                out.append({
                    "seed": s["seed"],
                    "winner": s["winner"],
                    "best_accepted_nonwinner": best,
                    **gap_entries(r, s["winner"], best),
                })
            conds[cond]["accepted_nonwinner_gap"] = out

        # winner vs strict v1.1 ground-truth label
        strict = STRICT.get(cond)
        if strict:
            conds[cond]["strict_label"] = strict
            conds[cond]["strict_label_gap"] = [
                {"seed": s["seed"], "winner": s["winner"],
                 **gap_entries(next(r for r in rs if r["seed"] == s["seed"]),
                               s["winner"], strict)}
                for s in seeds
            ]
    return conds


def write_md(path, conds):
    L = []
    L.append("# D2: T9 winner-to-runner-up margins (Amendment v1.3)")
    L.append("")
    L.append("## Units")
    L.append("")
    for k, v in UNITS.items():
        L.append(f"- **{k}:** {v}")
    L.append("")
    L.append("Winner / runner-up chosen among {HL, HP, HLP} (H0 excluded). "
             "Gap = runner-up mixed NLL - winner mixed NLL, in **mean nats per "
             "transition** (summed over D=64). Total = gap x 2,000. "
             "n10 = ceil(10 / gap).")
    L.append("")
    L.append("## Per-seed margins")
    L.append("")
    L.append("| cond | seed | winner | runner-up | gap/trans (nats) | gap total (nats) | n10 |")
    L.append("|---|---|---|---|---|---|---|")
    for cond in CONDITIONS:
        for s in conds[cond]["seeds"]:
            L.append(f"| {cond} | {s['seed']} | {s['winner']} | {s['runner_up']} "
                     f"| {s['gap_per_transition']:.4f} | {s['gap_total']:.2f} | {s['n10']} |")
    L.append("")
    L.append("## Summary (gap per transition, nats)")
    L.append("")
    L.append("'median n10' = ceil(10 / median gap). Per-seed n10 values are in the table above.")
    L.append("")
    L.append("| cond | min | median | max | median n10 | effectively tied |")
    L.append("|---|---|---|---|---|---|")
    for cond in CONDITIONS:
        c = conds[cond]
        g = c["gap_per_transition"]
        L.append(f"| {cond} | {g['min']:.4f} | {g['median']:.4f} | {g['max']:.4f} "
                 f"| {c['n10_median']:g} | {c['effectively_tied']} |")
    L.append("")
    L.append("## Winner vs best accepted-set non-winner (C5, C7, C12)")
    L.append("")
    for cond in ("C5", "C7", "C12"):
        L.append(f"### {cond} (accepted = {ACCEPTED[cond]})")
        L.append("")
        L.append("| seed | winner | best non-winner | gap/trans (nats) | gap total (nats) | n10 |")
        L.append("|---|---|---|---|---|---|")
        for s in conds[cond]["accepted_nonwinner_gap"]:
            L.append(f"| {s['seed']} | {s['winner']} | {s['best_accepted_nonwinner']} "
                     f"| {s['gap_per_transition']:.4f} | {s['gap_total']:.2f} | {s['n10']} |")
        L.append("")
    L.append("## Winner vs strict v1.1 label (C5 HL, C7 HLP, C12 HP)")
    L.append("")
    for cond in ("C5", "C7", "C12"):
        L.append(f"### {cond} (strict = {STRICT[cond]})")
        L.append("")
        L.append("| seed | winner | strict label | gap/trans (nats) | gap total (nats) | n10 |")
        L.append("|---|---|---|---|---|---|")
        for s in conds[cond]["strict_label_gap"]:
            L.append(f"| {s['seed']} | {s['winner']} | {STRICT[cond]} "
                     f"| {s['gap_per_transition']:.4f} | {s['gap_total']:.2f} | {s['n10']} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output dir (default a08_oll/results)")
    args = ap.parse_args()
    out_dir = args.out or RESULTS
    os.makedirs(out_dir, exist_ok=True)

    rows = load_rows()
    conds = analyze(rows)

    jpath = os.path.join(out_dir, "d2_margins.json")
    mpath = os.path.join(out_dir, "d2_margins.md")
    with open(jpath, "w") as f:
        json.dump({"units": UNITS, "n_transitions": N_TRANSITIONS,
                   "delta": DELTA, "tie_threshold": TIE_THRESHOLD,
                   "accepted": ACCEPTED, "strict": STRICT,
                   "conditions": conds}, f, indent=2)
    write_md(mpath, conds)

    print("Summary (gap per transition, nats; median n10):")
    for cond in CONDITIONS:
        c = conds[cond]
        g = c["gap_per_transition"]
        print(f"  {cond}: min={g['min']:.4f} median={g['median']:.4f} "
              f"max={g['max']:.4f}  median_n10={c['n10_median']:g}  "
              f"tied={c['effectively_tied']}")
    tied = [c for c in CONDITIONS if conds[c]["effectively_tied"]]
    print(f"effectively tied (<{TIE_THRESHOLD} nats/trans any seed): "
          f"{tied if tied else 'none'}")
    print(f"wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
