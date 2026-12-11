"""B10 oracle refit (spec 5.10, 6).

A ledger built from scratch on ``oracle.source_n`` transitions of the current
world (current appearance c and dynamics d), with identity lens and the same
centres procedure as the source ledger.  Its evaluation distances d_oracle_P and
d_oracle_U define recovery.  Distances are cached per (condition, seed, context)
under ``a08_oll/results/oracle_cache``.
"""
import json
import os

import torch

from .. import config as _config
from .. import evaluate, hypotheses, ledger, lens, world
from ..arbitrate import ROLE, lens_gen

ORACLE_EVAL_INDEX = 1000
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(HERE, "results", "oracle_cache")


def build_ledger(cfg, renderer, enc, c_ctx, d_ctx, n_source, n_holdout, generator):
    """Build a ledger on ``n_source`` (+ ``n_holdout`` held-out) transitions of
    context (c_ctx, d_ctx), with the same centres/bw/stats procedure as source."""
    wcfg = cfg["world"]
    lcfg = cfg["ledger"]
    n_total = n_source + n_holdout
    s = world.sample_states(n_total, generator)
    a = world.sample_actions(n_total, generator)
    sp = world.step(s, a, d_ctx, generator=generator, sigma_s=wcfg["sigma_s"],
                    world=wcfg["flow"], g=wcfg["g"], amp=wcfg["flow_amp"],
                    patch_push=wcfg["patch_push"])
    z = enc(renderer(s, c_ctx))
    zp = enc(renderer(sp, c_ctx))
    centres = ledger.select_centres(z[:n_source], lcfg["N0"], generator)
    bw = ledger.compute_bandwidth(centres, lcfg["bw_query"], lcfg["k"], generator)
    led = ledger.Ledger(lcfg["D"], lcfg["N_max"], lcfg["N0"], lcfg["k"], lcfg["alpha"],
                        centres, bw, familiarity_temp=lcfg["familiarity_temp"])
    led.add(z[:n_source], a[:n_source], zp[:n_source])
    led.solve()
    led.fit_stats(z[n_source:], a[n_source:], zp[n_source:])
    return led


def oracle_model(cfg, renderer, enc, c_ctx, d_ctx):
    """Identity lens + a fresh ledger on the current world (c_ctx, d_ctx)."""
    g = torch.Generator().manual_seed(_config.stream_seed(cfg, "oracle"))
    led = build_ledger(cfg, renderer, enc, c_ctx, d_ctx,
                       cfg["oracle"]["source_n"], cfg["ledger"]["holdout_n"], g)
    identity = hypotheses.new_lens(cfg, generator=lens_gen(cfg, ROLE["identity"]))
    return identity, led


def oracle_distances(cfg, renderer, enc, condition, c_ctx, d_ctx, cache_dir=None):
    """d_oracle_P, d_oracle_U for context (c_ctx, d_ctx), cached to disk."""
    cache_dir = cache_dir or CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    key = f"{condition}_{cfg['seed']}_{c_ctx}_{d_ctx}.json"
    path = os.path.join(cache_dir, key)
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return d["d_oracle_P"], d["d_oracle_U"]

    identity, led = oracle_model(cfg, renderer, enc, c_ctx, d_ctx)
    dP, dU, _, _ = evaluate.evaluate_point(
        cfg, renderer, enc, identity, led, condition, ORACLE_EVAL_INDEX,
        cfg["eval"]["n_episodes"], c_ctx=c_ctx, d_ctx=d_ctx)
    with open(path, "w") as f:
        json.dump({"condition": condition, "seed": cfg["seed"],
                   "c": c_ctx, "d": d_ctx, "d_oracle_P": dP, "d_oracle_U": dU}, f)
    return dP, dU
