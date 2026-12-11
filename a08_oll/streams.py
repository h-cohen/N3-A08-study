"""Stream protocol and condition table (spec 7).

The stream is i.i.d. and reset-based: each transition draws a fresh state from
P (w.p. 1 - p_other) or U (the complement of P), a fresh action, and steps the
true current world.  The (appearance, dynamics) context changes at t_c and (for
C8/C9) reverts at t_r.

All randomness derives from the base seed through named generators (offsets in
``configs/default.yaml``).
"""
import torch

from . import world

# --------------------------------------------------------------------------- #
# Condition table
# --------------------------------------------------------------------------- #
# Each condition: world flow, the post-change appearance context (c_change) and
# dynamics context (d_change), and whether it reverts at t_r.  ``c_change`` /
# ``d_change`` of None means no change (C11).
CONDITIONS = {
    "C1":   dict(world="default",   c_change="base",           d_change="patch_reverse"),
    "C2":   dict(world="default",   c_change="base",           d_change="patch_friction"),
    "C3":   dict(world="default",   c_change="base",           d_change="global_gain"),
    "C4":   dict(world="default",   c_change="lighting",       d_change="base"),
    "C5":   dict(world="default",   c_change="chanperm",       d_change="base"),
    "C6":   dict(world="default",   c_change="repaint",        d_change="base"),
    "C7":   dict(world="default",   c_change="lighting",       d_change="patch_reverse"),
    "C8":   dict(world="default",   c_change="lighting",       d_change="base",           reversion=True),
    "C9":   dict(world="default",   c_change="base",           d_change="patch_reverse",  reversion=True),
    "C10a": dict(world="symmetric", c_change="mirror",         d_change="base"),
    "C10b": dict(world="symmetric", c_change="base",           d_change="xflip_action"),
    "C11":  dict(world="default",   c_change=None,             d_change=None),
    "C12":  dict(world="default",   c_change="base",           d_change="patch_current"),
}

# Strict v1.1 ground-truth committed families (Amendment v1.3 D3; report-only).
STRICT_GT = {
    "C1": "HP", "C2": "HP", "C3": "HP", "C4": "HL", "C5": "HL",
    "C6": "HP", "C7": "HLP", "C12": "HP",
}

# v1.2 accepted committed families (Amendment v1.2 W1; C1/C2/C3 report-only).
ACCEPTED_V12 = {
    "C1": ["HP", "HLP"], "C2": ["HP", "HLP"], "C3": ["HP", "HLP"],
    "C4": ["HL"], "C5": ["HP", "HLP"], "C6": ["HP", "HLP"],
    "C7": ["HP", "HLP"], "C12": ["HP", "HLP"],
}

# C8/C9 first-episode accepted families (v1.2) and strict labels (v1.1).
ACCEPTED_V12_FIRST = {"C8": ["HL"], "C9": ["HP", "HLP"]}
STRICT_FIRST = {"C8": "HL", "C9": "HP"}

REVERSION_CONDITIONS = ("C8", "C9")


def world_of(condition):
    return CONDITIONS[condition]["world"]


def context(condition, t, t_c=256, t_r=1280):
    """(appearance, dynamics) context of transition index ``t`` (0-based)."""
    info = CONDITIONS[condition]
    if t < t_c:
        return ("base", "base")
    if info.get("reversion", False) and t >= t_r:
        return ("base", "base")
    c = info["c_change"] if info["c_change"] is not None else "base"
    d = info["d_change"] if info["d_change"] is not None else "base"
    return (c, d)


def eval_context(condition, t_eval, t_c=256, t_r=1280, T=2048):
    """Context in force at evaluation point ``t_eval`` (the context of transition
    index min(t_eval, T-1))."""
    return context(condition, min(t_eval, T - 1), t_c=t_c, t_r=t_r)


# --------------------------------------------------------------------------- #
# Region sampling
# --------------------------------------------------------------------------- #
def sample_U(n, generator):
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


def sample_U_far(n, generator, u_far_dist=0.15):
    """Uniform states over U_far (complement of P at distance > u_far_dist)."""
    if n == 0:
        return torch.zeros(0, 2, dtype=torch.float32)
    out = []
    remaining = n
    while remaining > 0:
        cand = world.sample_states(remaining, generator)
        keep = world.in_U_far(cand, u_far_dist)
        out.append(cand[keep])
        remaining -= int(keep.sum())
    return torch.cat(out, dim=0)[:n]


def sample_stream_states(n, generator, p_other):
    """States under the stream visitation mix: P w.p. 1-p_other, else U."""
    inP = torch.rand(n, generator=generator) < (1.0 - p_other)
    n_p = int(inP.sum())
    s = torch.zeros(n, 2, dtype=torch.float32)
    s[inP] = world.sample_patch(n_p, generator)
    s[~inP] = sample_U(int((~inP).sum()), generator)
    return s


def sample_region(n, region_set, generator, u_far_dist=0.15):
    if region_set == "P":
        return world.sample_patch(n, generator)
    return sample_U_far(n, generator, u_far_dist)


# --------------------------------------------------------------------------- #
# Stream generation
# --------------------------------------------------------------------------- #
def generate_stream(cfg, renderer, enc, condition, p_other, generator, T=None):
    """Pre-generate the deployment stream: z (T, D), a (T, 2), zp (T, D),
    in_patch (T,) under the condition's context schedule."""
    from . import config as _config

    wcfg = cfg["world"]
    t_c = cfg["streams"]["t_c"]
    t_r = cfg["streams"]["t_r"]
    T = T if T is not None else cfg["streams"]["T"]
    wflow = world_of(condition)

    s = sample_stream_states(T, generator, p_other)
    a = world.sample_actions(T, generator)

    z = torch.zeros(T, cfg["ledger"]["D"], dtype=torch.float32)
    zp = torch.zeros(T, cfg["ledger"]["D"], dtype=torch.float32)
    for t in range(T):
        c, d = context(condition, t, t_c=t_c, t_r=t_r)
        sp = world.step(s[t:t + 1], a[t:t + 1], d, generator=generator,
                        sigma_s=wcfg["sigma_s"], world=wflow, g=wcfg["g"],
                        amp=wcfg["flow_amp"], patch_push=wcfg["patch_push"])
        z[t] = enc(renderer(s[t:t + 1], c))[0]
        zp[t] = enc(renderer(sp, c))[0]
    return z, a, zp, world.in_patch(s)


def heldout_sample(cfg, renderer, enc, condition, t, region, n, generator):
    """``n`` fresh transitions of the current world (context at ``t``), from
    region P or U (the complement of P).  Returns (z, a, zp)."""
    c, d = context(condition, min(t, cfg["streams"]["T"] - 1),
                   cfg["streams"]["t_c"], cfg["streams"]["t_r"])
    if region == "P":
        s = world.sample_patch(n, generator)
    else:
        s = sample_U(n, generator)
    a = world.sample_actions(n, generator)
    wcfg = cfg["world"]
    sp = world.step(s, a, d, generator=generator, sigma_s=wcfg["sigma_s"],
                    world=world_of(condition), g=wcfg["g"], amp=wcfg["flow_amp"],
                    patch_push=wcfg["patch_push"])
    z = enc(renderer(s, c))
    zp = enc(renderer(sp, c))
    return z, a, zp
