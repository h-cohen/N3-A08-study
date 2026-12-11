"""Evaluation episodes (spec 5.10) and the B10 oracle refit.

Evaluation episodes never feed the learner.  At each evaluation point we run
``n_episodes`` episodes per region set (P and U_far): sample start/goal, generate
NC candidates, pick the best under the model in use (canonical rollout), execute
it open-loop in the true current world, and record the final true distance d.
The oracle candidate d* is the best of the same candidates under the true
deterministic dynamics.  Fixed seeds per (seed, eval index, region set, episode).
"""
import torch

from . import config, world
from .planner import Planner
from .streams import eval_context, sample_region, world_of


def eval_episode_seed(cfg, seed, eval_index, region_set, episode):
    base = config.stream_seed(cfg, "eval")
    rs = 0 if region_set == "P" else 1
    return base + eval_index * 10000 + rs * 1000 + episode


def _step_batch(s, a, d, wflow, wcfg):
    return world.step(s, a, d, generator=None, sigma_s=0.0, world=wflow,
                      g=wcfg["g"], amp=wcfg["flow_amp"],
                      patch_push=wcfg["patch_push"])


def evaluate_point(cfg, renderer, enc, model_lens, model_ledger, condition,
                   eval_index, n_episodes, planner=None, c_ctx=None, d_ctx=None):
    """Run evaluation episodes at evaluation point ``eval_index``.

    Returns ``(d_P, d_U, dstar_P, dstar_U)``: the mean final true distance of the
    model's best candidate (d) and of the oracle candidate (d*) per region set.
    If ``c_ctx``/``d_ctx`` are given they override the context implied by
    ``eval_index`` (used by the B10 oracle refit).
    """
    planner = planner or Planner(cfg["planner"]["NC"], cfg["planner"]["H"])
    wcfg = cfg["world"]
    wflow = world_of(condition)
    if c_ctx is None or d_ctx is None:
        t_eval = cfg["streams"]["eval_start"] + eval_index * cfg["streams"]["eval_every"]
        c_ctx, d_ctx = eval_context(condition, t_eval, cfg["streams"]["t_c"],
                                    cfg["streams"]["t_r"], cfg["streams"]["T"])
    u_far = cfg["patch"]["u_far_dist"]

    out = {}
    for region_set in ("P", "U"):
        ds = []
        dstars = []
        for ep in range(n_episodes):
            g = torch.Generator().manual_seed(
                eval_episode_seed(cfg, cfg["seed"], eval_index, region_set, ep))
            s0 = sample_region(1, region_set, g, u_far)
            sg = sample_region(1, region_set, g, u_far)
            cand = planner.candidates(g)
            z0 = enc(renderer(s0, c_ctx))
            zg = enc(renderer(sg, c_ctx))
            best = planner.plan(model_lens, model_ledger, z0, zg, cand)
            # execute open-loop in the true current world (with process noise)
            s = s0.clone()
            for tt in range(planner.H):
                s = world.step(s, best[tt:tt + 1], d_ctx, generator=g,
                               sigma_s=wcfg["sigma_s"], world=wflow, g=wcfg["g"],
                               amp=wcfg["flow_amp"], patch_push=wcfg["patch_push"])
            ds.append(float((s - sg).norm(dim=-1)))
            dstars.append(planner.plan_dstar(
                cand, s0, sg, lambda sb, ab: _step_batch(sb, ab, d_ctx, wflow, wcfg)))
        out[region_set] = (sum(ds) / len(ds), sum(dstars) / len(dstars))
    return out["P"][0], out["U"][0], out["P"][1], out["U"][1]
