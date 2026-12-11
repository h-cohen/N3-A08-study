"""Spec v1.2 W3 gate + W2 confusion table from T9 dev-seed evidence.

Reads ``results/t9.json`` (dev seeds 0-2) and ``results/t9_devB.json`` (dev-B
seeds 3-5) and writes ``results/t9_gate_v12.md`` with:

- W3: for C4, C5, C7, C12 the T9 winner (best mixed-visitation raw V1 NLL
  among {HL, HP, HLP}; H0 excluded) must lie in the W1 accepted set in
  >= 2 of 3 seeds, separately for dev seeds 0-2 and dev-B seeds 3-5.
- W2: a lens-vs-pages confusion table (rows C1,C2,C4,C5,C7,C12; columns
  HL / HP / HLP winner counts) over seeds 0-5, plus the per-seed mixed NLL
  margin between the winner and the runner-up.

Accepted sets (W1): C4 -> {HL}; C5 -> {HP, HLP}; C7 -> {HP, HLP};
C12 -> {HP, HLP}.  C1, C2 are report-only.
"""
import argparse
import json
import os

ACCEPTED = {"C4": ["HL"], "C5": ["HP", "HLP"],
            "C7": ["HP", "HLP"], "C12": ["HP", "HLP"]}
GATED = ["C4", "C5", "C7", "C12"]
REPORT_ONLY = ["C1", "C2"]
HYPS = ["HL", "HP", "HLP"]


def load(path):
    with open(path) as f:
        return json.load(f)


def winner_and_margin(row):
    """Winner among {HL, HP, HLP} (H0 excluded) and its margin over the
    runner-up (both by mixed NLL)."""
    vals = {h: row[h]["mixed"] for h in HYPS}
    order = sorted(HYPS, key=lambda h: vals[h])
    winner = order[0]
    margin = vals[order[1]] - vals[winner]
    return winner, margin


def group_rows(rows):
    """Map condition -> {seed: row}, and the sorted seed list."""
    by_cond = {}
    for r in rows:
        by_cond.setdefault(r["condition"], {})[r["seed"]] = r
    return by_cond


def w3(rows, seeds):
    by_cond = group_rows(rows)
    out = {}
    for cond in GATED:
        wins = []
        for seed in seeds:
            r = by_cond[cond][seed]
            w, _ = winner_and_margin(r)
            wins.append(w)
        n = sum(1 for w in wins if w in ACCEPTED[cond])
        out[cond] = {"winners": wins, "accepted": list(ACCEPTED[cond]),
                     "wins": n, "pass": n >= 2}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    base = args.results_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "results")
    dev = load(os.path.join(base, "t9.json"))
    devb = load(os.path.join(base, "t9_devB.json"))

    dev_seeds = list(dev["seeds"])
    devb_seeds = list(devb["seeds"])
    all_seeds = dev_seeds + devb_seeds
    all_rows = dev["rows"] + devb["rows"]

    w3_dev = w3(dev["rows"], dev_seeds)
    w3_devb = w3(devb["rows"], devb_seeds)

    # W2 confusion table (rows C1..C12, columns HL/HP/HLP) over seeds 0-5.
    by_cond = group_rows(all_rows)
    confusion = {}
    for cond in ["C1", "C2", "C4", "C5", "C7", "C12"]:
        counts = {h: 0 for h in HYPS}
        for seed in all_seeds:
            w, _ = winner_and_margin(by_cond[cond][seed])
            counts[w] += 1
        confusion[cond] = counts

    # Per-seed margins.
    margins = {}
    for cond in ["C1", "C2", "C4", "C5", "C7", "C12"]:
        margins[cond] = {}
        for seed in all_seeds:
            w, m = winner_and_margin(by_cond[cond][seed])
            margins[cond][seed] = (w, m)

    lines = []
    lines.append("# T9 gate under spec v1.2 (W3) + W2 confusion table")
    lines.append("")
    lines.append("- winner = best mixed-visitation raw V1 NLL among {HL, HP, HLP} "
                 "(H0 excluded); margin = runner-up NLL - winner NLL (nats).")
    lines.append(f"- dev seeds (t9.json): {dev_seeds}; "
                 f"dev-B seeds (t9_devB.json): {devb_seeds}.")
    lines.append("")
    lines.append("## W3 gate (accepted set, >= 2 of 3 seeds per seed group)")
    lines.append("")
    lines.append("| condition | accepted set | dev winners (0/1/2) | dev wins | dev pass | "
                 "dev-B winners (3/4/5) | dev-B wins | dev-B pass |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for cond in GATED:
        d = w3_dev[cond]
        b = w3_devb[cond]
        lines.append(
            f"| {cond} | {d['accepted']} | {' / '.join(d['winners'])} | "
            f"{d['wins']}/3 | {d['pass']} | {' / '.join(b['winners'])} | "
            f"{b['wins']}/3 | {b['pass']} |")
    lines.append("")
    lines.append("## W2 lens-vs-pages confusion table (winner counts, seeds 0-5)")
    lines.append("")
    lines.append("| condition | HL wins | HP wins | HLP wins |")
    lines.append("|---|---|---|---|")
    for cond in ["C1", "C2", "C4", "C5", "C7", "C12"]:
        c = confusion[cond]
        lines.append(f"| {cond} | {c['HL']} | {c['HP']} | {c['HLP']} |")
    lines.append("")
    lines.append("## Per-seed mixed NLL margin (winner vs runner-up, nats)")
    lines.append("")
    lines.append("| condition | seed | winner | margin |")
    lines.append("|---|---|---|---|")
    for cond in ["C1", "C2", "C4", "C5", "C7", "C12"]:
        for seed in all_seeds:
            w, m = margins[cond][seed]
            lines.append(f"| {cond} | {seed} | {w} | {m:.4f} |")
    lines.append("")

    out = os.path.join(base, "t9_gate_v12.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))

    print("W3 dev:")
    for cond in GATED:
        d = w3_dev[cond]
        print(f"  {cond}: winners={d['winners']} accepted={d['accepted']} "
              f"{d['wins']}/3 pass={d['pass']}")
    print("W3 dev-B:")
    for cond in GATED:
        b = w3_devb[cond]
        print(f"  {cond}: winners={b['winners']} accepted={b['accepted']} "
              f"{b['wins']}/3 pass={b['pass']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
