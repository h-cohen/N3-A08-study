"""Report builder (spec 9, 11).  Reads ``results/runs.jsonl`` and
``configs/calibration.yaml`` and writes ``results/REPORT.md`` with per-gate
tables and per-run/per-episode details.
"""
import argparse
import json
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs.jsonl")
CAL = os.path.join(HERE, "configs", "calibration.yaml")
OUT = os.path.join(HERE, "results", "REPORT.md")


def load_runs():
    if not os.path.exists(RUNS):
        return []
    out = []
    with open(RUNS) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def fmt(x, nd=3):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def build(runs):
    L = []
    if os.path.exists(CAL):
        cal = yaml.safe_load(open(CAL))
        L.append("# N3-A08 OLL Stage 1 — report (batch 2a)")
        L.append("")
        L.append(f"- calibrated CUSUM h = **{cal['h']}** (k = {cal['k']}, "
                 f"calibration_n = {cal['calibration_n']})")
        for r in cal.get("seeds", []):
            L.append(f"  - seed {r['seed']}: mu_s={r['mu_s']:.3f} sd_s={r['sd_s']:.3f} "
                     f"max_C={r['max_C']:.3f}")
        L.append("")
    L.append("## Runs")
    L.append("")
    L.append("| condition | method | seed | p_other | R | R_rev | damage | false_alarms | "
             "attr_v12 | attr_strict | wall_s | peak_ram_mb | lib_bytes |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(runs, key=lambda x: (x["condition"], x["seed"], x["method"])):
        s = r["summary"]
        L.append(f"| {r['condition']} | {r['method']} | {r['seed']} | {r['p_other']} | "
                 f"{fmt(s.get('R'))} | {fmt(s.get('R_rev'))} | {fmt(s.get('damage'))} | "
                 f"{s['false_alarms']} | {fmt(r.get('attribution_correct_v12'))} | "
                 f"{fmt(r.get('attribution_correct_strict'))} | "
                 f"{fmt(s['wall_s'], 1)} | {fmt(s.get('peak_ram_mb'), 0)} | "
                 f"{s['lib_bytes']} |")
    L.append("")
    L.append("## Episodes")
    L.append("")
    L.append("| condition | t_alarm | t_commit | family | margin | forced | n | det_J | "
             "mse_P | mse_U |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(runs, key=lambda x: (x["condition"], x["seed"])):
        for e in r["episodes"]:
            L.append(f"| {r['condition']} | {e['t_alarm']} | {e['t_commit']} | "
                     f"{e['family']} | {fmt(e.get('margin'), 1)} | {e['forced']} | "
                     f"{e.get('n_transitions')} | {fmt(e.get('det_j'))} | "
                     f"{fmt(e.get('mse_ratio_P'))} | {fmt(e.get('mse_ratio_U'))} |")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS)
    args = ap.parse_args()
    runs = load_runs()
    text = build(runs)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(text)
    print(text)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
