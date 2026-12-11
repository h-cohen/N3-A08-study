"""Resumable sweep driver (spec 11).

Builds the job list from CLI, skips (condition, p_other, seed, method) tuples
already present in ``a08_oll/results/runs.jsonl``, and runs the remainder in a
process pool (one core each; ``torch.set_num_threads(1)`` per worker).  Results
are appended to runs.jsonl under ``flock``.
"""
import argparse
import datetime
import fcntl
import json
import os
import time

import torch

torch.set_num_threads(1)

from . import config, run as run_mod

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs.jsonl")

ALL_CONDITIONS = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9",
                  "C10a", "C10b", "C11", "C12"]


def done_keys(path=RUNS):
    if not os.path.exists(path):
        return set()
    keys = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((d.get("condition"), d.get("p_other"), d.get("seed"),
                      d.get("method")))
    return keys


def _worker(job):
    condition, p_other, seed, method, smoke, h = job
    cfg = config.load_config()
    result = run_mod.run(cfg, condition, p_other, seed, method, h, smoke=smoke)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    result["run_id"] = f"E01_{ts}_{condition}_{method}_s{seed}_p{p_other}"
    result["timestamp"] = datetime.datetime.now().isoformat()
    return result


def _append(results):
    os.makedirs(os.path.dirname(RUNS), exist_ok=True)
    with open(RUNS, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for r in results:
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(ALL_CONDITIONS))
    ap.add_argument("--p-other", default="0.3")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--methods", default="OLL")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    conditions = args.conditions.split(",")
    p_others = [float(x) for x in args.p_other.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    methods = args.methods.split(",")
    h = args.h if args.h is not None else (run_mod.SMOKE_H if args.smoke else run_mod.load_h())

    jobs = [(c, p, s, m, args.smoke, h)
            for c in conditions for p in p_others for s in seeds for m in methods]
    done = done_keys()
    jobs = [j for j in jobs
            if (j[0], j[1], j[2], j[3]) not in done]
    if not jobs:
        print("all jobs already present in runs.jsonl")
        return

    print(f"running {len(jobs)} jobs with {args.workers} workers")
    t0 = time.time()
    if args.workers <= 1:
        for j in jobs:
            _append([_worker(j)])
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, j): j for j in jobs}
            from concurrent.futures import as_completed
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:  # noqa: BLE001
                    print(f"  FAILED {j[0]} s{j[2]}: {e!r}", flush=True)
                    continue
                _append([r])
                print(f"  done {r['condition']} s{r['seed']} "
                      f"wall={r['summary']['wall_s']:.1f}s "
                      f"ram={r['summary']['peak_ram_mb']:.0f}MB "
                      f"R={r['summary']['R']}", flush=True)
    print(f"finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
