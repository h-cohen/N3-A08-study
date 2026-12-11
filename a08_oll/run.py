"""End-to-end OLL run driver (spec 8, batch 2).

    python run.py --condition C4 --p_other 0.3 --seed 10 --method OLL

Methods in this batch: OLL, B2 (A06 release-only), B10 (oracle refit).  Appends
one JSON line per run to ``a08_oll/results/runs.jsonl``.  ``--smoke`` uses a tiny
stream (< 2 min).
"""
import argparse
import copy
import json
import os
import resource
import sys
import time

import torch

torch.set_num_threads(1)

from . import (arbitrate, audit, config, encoder, evaluate, hypotheses, ledger,
               lens, library, metrics, planner, render, streams, world)
from .baselines import b10_oracle_refit
from .planner import Planner

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
RUNS_JSONL = os.path.join(RESULTS_DIR, "runs.jsonl")
CALIBRATION = os.path.join(HERE, "configs", "calibration.yaml")

SMOKE_OVERRIDES = {
    "ledger": {"source_n": 2000, "holdout_n": 200, "N0": 128, "N_max": 192,
               "bw_query": 50, "grow_cap": 64},
    "lens": {"steps_cold": 10, "steps_warm": 5},
    "streams": {"T": 384, "t_c": 128, "t_r": 256, "eval_start": 64, "eval_every": 64},
    "eval": {"n_episodes": 4, "nll_n": 100, "mse_n": 100},
    "oracle": {"source_n": 2000},
    "audit": {"std_n": 200, "calibration_n": 2000},
}
SMOKE_H = 5.0


def load_h():
    import yaml
    with open(CALIBRATION) as f:
        return float(yaml.safe_load(f)["h"])


def _canonical(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------- #
# B2 (A06 release-only) state
# --------------------------------------------------------------------------- #
class B2State:
    def __init__(self, t_alarm, cfg, M_lens, M_ledger):
        self.t_alarm = t_alarm
        self.cfg = cfg
        self.anchor = M_ledger
        self.lens = M_lens
        self.ledger = M_ledger
        self.buf_z, self.buf_a, self.buf_zp = [], [], []

    def add(self, z, a, zp):
        self.buf_z.append(z)
        self.buf_a.append(a)
        self.buf_zp.append(zp)
        m = self.cfg["arbitration"]["m"]
        every = self.cfg["arbitration"]["page_refit_every"] * m
        if len(self.buf_z) % every == 0 and len(self.buf_z) > 0:
            bz = torch.stack(self.buf_z)
            ba = torch.stack(self.buf_a)
            bzp = torch.stack(self.buf_zp)
            self.ledger, _, _ = hypotheses.fit_hp(self.anchor, bz, ba, bzp,
                                                  self.cfg, l=self.lens,
                                                  selective=False)


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def _eval_nll(cfg, renderer, enc, condition, eval_index, model_lens, model_ledger):
    t_eval = cfg["streams"]["eval_start"] + eval_index * cfg["streams"]["eval_every"]
    n = cfg["eval"]["nll_n"]
    out = {}
    for region in ("P", "U"):
        g = torch.Generator().manual_seed(
            config.stream_seed(cfg, "heldout") + eval_index * 2 + (0 if region == "P" else 1))
        z, a, zp = streams.heldout_sample(cfg, renderer, enc, condition, t_eval,
                                          region, n, g)
        with torch.no_grad():
            nll = lens.raw_nll(model_lens, model_ledger, z, a, zp)
        out[region] = float(nll.mean())
    return out["P"], out["U"]


def _committed_lens_diagnostics(cfg, renderer, enc, condition, t_commit,
                                committed_lens, committed_ledger, episode_index):
    """det J and held-out raw-MSE ratio vs identity (500 P and 500 U)."""
    det_j = float(committed_lens.detJ.item())
    n = cfg["eval"]["mse_n"]
    ratios = {}
    for region in ("P", "U"):
        g = torch.Generator().manual_seed(
            config.stream_seed(cfg, "heldout") + 100000 + episode_index * 2 +
            (0 if region == "P" else 1))
        z, a, zp = streams.heldout_sample(cfg, renderer, enc, condition, t_commit,
                                          region, n, g)
        with torch.no_grad():
            # identity lens (canonical == raw) with the committed ledger
            mse_id = ((zp - (z + committed_ledger.predict(z, a))) ** 2).sum(-1).mean()
            mse_l = ((zp - lens.raw_prediction(committed_lens, committed_ledger, z, a)) ** 2).sum(-1).mean()
        ratios[region] = float(mse_l / mse_id)
    return det_j, ratios["P"], ratios["U"]


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #
def run(cfg, condition, p_other, seed, method, h, smoke=False):
    t0 = time.time()
    c = copy.deepcopy(cfg)
    c["seed"] = seed
    c["streams"]["p_other"] = p_other
    if smoke:
        for section, over in SMOKE_OVERRIDES.items():
            for k, v in over.items():
                c.setdefault(section, {})[k] = v

    renderer = render.Renderer(seed, D=c["render"]["D"],
                               chanperm_frac=c["render"]["chanperm_frac"])
    enc = encoder.Encoder(seed, D=c["encoder"]["D"])
    source = ledger.build_source_ledger(c, renderer, enc)
    print(f"[run] source built {time.time()-t0:.1f}s", file=sys.stderr, flush=True)
    identity = hypotheses.new_lens(
        c, generator=torch.Generator().manual_seed(config.stream_seed(c, "lens_init")))

    T = c["streams"]["T"]
    t_c = c["streams"]["t_c"]
    t_r = c["streams"]["t_r"]
    eval_start = c["streams"]["eval_start"]
    eval_every = c["streams"]["eval_every"]
    n_episodes = c["eval"]["n_episodes"]

    # oracle distances (method-independent; cached)
    d_oracle_P = d_oracle_U = None
    d_src_P = d_src_U = None
    has_change = condition != "C11"
    if has_change:
        oc, od = streams.context(condition, t_c, t_c, t_r)
        d_oracle_P, d_oracle_U = b10_oracle_refit.oracle_distances(
            c, renderer, enc, condition, oc, od)
    if condition in streams.REVERSION_CONDITIONS:
        d_src_P, d_src_U = b10_oracle_refit.oracle_distances(
            c, renderer, enc, condition, "base", "base")
    print(f"[run] oracle done {time.time()-t0:.1f}s", file=sys.stderr, flush=True)

    if method == "B10":
        return {
            "condition": condition, "p_other": p_other, "seed": seed, "method": method,
            "h_cusum": h, "evals": [], "episodes": [],
            "summary": {"d_oracle_P": d_oracle_P, "d_oracle_U": d_oracle_U,
                        "wall_s": time.time() - t0,
                        "peak_ram_mb": _peak_ram_mb()},
            "attribution_correct_v12": None, "attribution_correct_strict": None,
        }

    lib = library.Library()
    lib.add_source(identity)
    mu_s, sd_s = audit.compute_surprise_stats(c, renderer, enc, identity, source)
    auditor = audit.Auditor(mu_s, sd_s, h, k=c["audit"]["k"])

    stream_gen = torch.Generator().manual_seed(config.stream_seed(c, "stream"))
    z, a, zp, _ = streams.generate_stream(c, renderer, enc, condition, p_other, stream_gen)

    M_lens = identity
    M_ledger = source
    M_family = "H0"
    M_entry_id = 0
    plan = Planner(c["planner"]["NC"], c["planner"]["H"])

    evals = []
    episodes = []
    episode = None
    b2 = None
    eval_points = set(range(eval_start, T + 1, eval_every))

    for t in range(T):
        zt, at, zpt = z[t], a[t], zp[t]
        if episode is None and b2 is None:
            s_t = auditor.surprise(M_lens, M_ledger, zt, at, zpt)
            auditor.update(s_t)
            if auditor.alarmed():
                print(f"[run] ALARM at t={t} C={auditor.C:.2f} "
                      f"({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
                if method == "OLL":
                    episode = arbitrate.Episode(t, c, M_lens, M_ledger, lib, M_entry_id)
                else:  # B2
                    b2 = B2State(t, c, M_lens, M_ledger)
                    episodes.append({
                        "t_alarm": t, "t_commit": t, "family": "HP", "margin": None,
                        "forced": False, "switches": 0, "n_transitions": 0,
                        "det_j": float(M_lens.detJ.item()), "mse_ratio_P": None,
                        "mse_ratio_U": None, "cl": {},
                    })
                auditor.reset()
        elif episode is not None:
            if episode.add(zt, at, zpt):
                res = episode.result
                M_lens = res["new_lens"]
                M_ledger = res["new_ledger"]
                M_family = res["family"]
                M_entry_id = res["new_entry"]
                episodes.append(_episode_log(c, renderer, enc, condition, res,
                                             len(episodes)))
                print(f"[run] episode committed at t={t}: {res['family']} "
                      f"t_alarm={res['t_alarm']} n={res['n_transitions']} "
                      f"margin={res['margin']:.1f} forced={res['forced']} "
                      f"({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
                episode = None
        else:  # b2 active
            b2.add(zt, at, zpt)
            M_ledger = b2.ledger
            M_family = "HP"

        if (t + 1) in eval_points:
            eval_index = (t + 1 - eval_start) // eval_every
            if episode is not None:
                pl, pled, pname = episode.current_model()
                dP, dU, dsP, dsU = evaluate.evaluate_point(
                    c, renderer, enc, pl, pled, condition, eval_index, n_episodes,
                    planner=plan)
                mi, prov = pname, True
            else:
                dP, dU, dsP, dsU = evaluate.evaluate_point(
                    c, renderer, enc, M_lens, M_ledger, condition, eval_index,
                    n_episodes, planner=plan)
                mi, prov = M_family, False
            nll_P, nll_U = _eval_nll(c, renderer, enc, condition, eval_index,
                                     M_lens if episode is None else pl,
                                     M_ledger if episode is None else pled)
            evals.append({"t": t + 1, "d_P": dP, "d_U": dU, "dstar_P": dsP,
                          "dstar_U": dsU, "nll_P": nll_P, "nll_U": nll_U,
                          "model_in_use": mi, "provisional": prov})

    # ------------------------------------------------------------------ #
    # summary
    # ------------------------------------------------------------------ #
    summ = {
        "R": None, "R_rev": None, "damage": None,
        "false_alarms": metrics.false_alarms(episodes, condition, t_c),
        "wall_s": time.time() - t0, "peak_ram_mb": _peak_ram_mb(),
        "lib_bytes": lib.size_bytes(),
        "d_oracle_P": d_oracle_P, "d_oracle_U": d_oracle_U,
    }
    if has_change:
        summ["R"] = metrics.R_from_evals(evals, t_c, d_oracle_P, d_oracle_U, T)
    if condition in streams.REVERSION_CONDITIONS:
        summ["R_rev"] = metrics.R_from_evals(evals, t_r, d_src_P, d_src_U, T)
    if condition in ("C1", "C2", "C6"):
        summ["damage"] = metrics.damage(evals, t_c, eval_start)
    v12, strict = metrics.attribution_correct(condition, episodes, t_c, t_r)

    result = {
        "condition": condition, "p_other": p_other, "seed": seed, "method": method,
        "h_cusum": h, "evals": evals, "episodes": episodes, "summary": summ,
        "attribution_correct_v12": v12, "attribution_correct_strict": strict,
    }
    # C11 alarm logging with the committed family (spec D1)
    if condition == "C11" and episodes:
        result["c11_alarms"] = [e["family"] for e in episodes]
    # HL/HLP commit on C1/C2/C12 (spec D1)
    if condition in ("C1", "C2", "C12"):
        result["hl_hlp_commits"] = [e["family"] for e in episodes
                                    if e["family"] in ("HL", "HLP")]
    return result


def _episode_log(cfg, renderer, enc, condition, res, episode_index):
    det_j, rP, rU = _committed_lens_diagnostics(
        cfg, renderer, enc, condition, res["t_commit"], res["new_lens"],
        res["new_ledger"], episode_index)
    return {
        "t_alarm": res["t_alarm"], "t_commit": res["t_commit"],
        "family": res["family"], "margin": res["margin"], "forced": res["forced"],
        "switches": res["switches"], "n_transitions": res["n_transitions"],
        "det_j": det_j, "mse_ratio_P": rP, "mse_ratio_U": rU, "cl": res["cl"],
    }


def _peak_ram_mb():
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--p_other", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--method", default="OLL", choices=["OLL", "B2", "B10"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--no-append", action="store_true", help="print result, do not append")
    args = ap.parse_args()

    cfg = config.load_config()
    h = args.h if args.h is not None else (SMOKE_H if args.smoke else load_h())
    result = run(cfg, args.condition, args.p_other, args.seed, args.method, h,
                 smoke=args.smoke)

    if not args.no_append:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M")
        run_id = f"E01_{ts}_{args.condition}_{args.method}_s{args.seed}"
        line = dict(result)
        line["run_id"] = run_id
        line["timestamp"] = datetime.datetime.now().isoformat()
        with open(RUNS_JSONL, "a") as f:
            f.write(_canonical(line) + "\n")
    print(_canonical(result))


if __name__ == "__main__":
    main()
