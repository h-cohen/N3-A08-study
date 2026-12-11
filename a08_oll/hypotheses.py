"""Hypothesis fits for batch 1 (spec 5.8; Amendment v1.1).

HL, HP and HLP, each recomputed from the source ledger and the whole buffer.
No arbitration loop, alarm or baselines here (batch 2).  The V7 page-release
selectivity rule is behind ``selective=`` and is OFF by default.
"""
import copy

import torch

from . import lens


def clone_ledger(led):
    """Independent copy of a ledger (shares only immutable scalars)."""
    new = copy.copy(led)
    new.centres = led.centres.clone()
    new.active = led.active.clone()
    new.G = led.G.clone()
    new.Y = led.Y.clone()
    new.W = led.W.clone()
    new._chol = None
    new.sigma_d_sq = led.sigma_d_sq.clone()
    new.s_d_sq = led.s_d_sq.clone()
    return new


def new_lens(cfg, generator=None):
    """A fresh identity-initialised lens (P = 0, b = 0)."""
    return lens.Lens(D=cfg["ledger"]["D"], r=cfg["lens"]["r"], generator=generator,
                     Q_std=cfg["lens"]["Q_std"], det_floor=cfg["lens"]["det_floor"])


def _release_set(gi, w, flag, threshold):
    """Spec 5.8 step 2 (v1.0 rule): centres with weight > threshold in any
    flagged transition."""
    if not bool(flag.any()):
        return []
    fw = w[flag]
    fgi = gi[flag]
    mask = fw > threshold
    return torch.unique(fgi[mask]).tolist()


def _selective_release(led, gi, w, flag):
    """V7: release centre j only if >= 50% of its activation mass over B comes
    from flagged transitions."""
    total = torch.zeros(led.N_max, dtype=torch.float32)
    total.scatter_add_(0, gi.reshape(-1), w.reshape(-1))
    flagged = torch.zeros(led.N_max, dtype=torch.float32)
    if bool(flag.any()):
        flagged.scatter_add_(0, gi[flag].reshape(-1), w[flag].reshape(-1))
    frac = flagged / total.clamp_min(1e-12)
    return (frac >= 0.5).nonzero(as_tuple=False).flatten().tolist()


def fit_hl(source, z, a, zp, cfg, l=None, generator=None):
    """HL: lens refit on B; ledger unchanged.  Returns (lens, ledger)."""
    if l is None:
        l = new_lens(cfg, generator=generator)
    l = lens.fit_lens(source, l, z, a, zp,
                      steps=cfg["lens"]["steps_cold"], lr=cfg["lens"]["lr"],
                      lambda_theta=cfg["lens"]["lambda_theta"])
    return l, source


def fit_hp(source, z, a, zp, cfg, l=None, selective=False, generator=None):
    """HP (spec 5.8 steps 1-5): page release and growth on B, identity lens
    relative to M.  Returns (ledger, released_ids, grown_ids)."""
    led = clone_ledger(source)
    if l is None:
        l = new_lens(cfg, generator=generator)

    # step 1: canonical codes + squared residuals under the current lens
    u = l(z)
    up = l(zp)
    delta = led.predict(u, a)
    resid2 = ((up - u - delta) ** 2).sum(-1)          # (B,)
    flag = resid2 > led.tau95

    # step 2: release set
    gi, w, _ = led._feats_sparse(u, a)
    if selective:
        S = _selective_release(led, gi, w, flag)
    else:
        S = _release_set(gi, w, flag, cfg["ledger"]["release_weight_threshold"])

    # step 3: release
    led.release(S)

    # step 4: grow at canonical codes with kappa < kappa_min (cap applied)
    kappa = led.kernel_mass(u)
    grow_idx = (kappa < led.kappa_min).nonzero(as_tuple=False).flatten()
    grown = led.grow(u[grow_idx], cap=cfg["ledger"]["grow_cap"])

    # step 5: add all of B, solve
    led.add(u, a, up)
    led.solve()

    return led, S, grown


def fit_hlp(source, z, a, zp, cfg, selective=False, generator=None,
            hlp_superset=False):
    """HLP: lens refit on B (as HL), then pages on what remains (as HP).
    Returns (lens, ledger, released_ids, grown_ids).

    ``hlp_superset=True`` (OFF by default): return HLP* = whichever of
    {HP (pages under identity lens), HLP} has the lower mean training-buffer
    NLL on the same buffer B (the data it was fitted on; no held-out data).
    """
    l = new_lens(cfg, generator=generator)
    l = lens.fit_lens(source, l, z, a, zp,
                      steps=cfg["lens"]["steps_cold"], lr=cfg["lens"]["lr"],
                      lambda_theta=cfg["lens"]["lambda_theta"])
    led, S, grown = fit_hp(source, z, a, zp, cfg, l=l, selective=selective)
    if not hlp_superset:
        return l, led, S, grown

    # HLP* : pick the lower mean training-buffer NLL over {HP, HLP}.
    identity = new_lens(cfg, generator=generator)
    hp_led, S_hp, grown_hp = fit_hp(source, z, a, zp, cfg, l=None,
                                    selective=selective, generator=generator)
    with torch.no_grad():
        nll_hlp = lens.raw_nll(l, led, z, a, zp).mean()
        nll_hp = lens.raw_nll(identity, hp_led, z, a, zp).mean()
    if nll_hp < nll_hlp:
        return identity, hp_led, S_hp, grown_hp
    return l, led, S, grown
