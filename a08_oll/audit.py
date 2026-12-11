"""Alarm / change detection (spec 5.7).

Surprise s_t = -ell_current(z_t, a_t, z_{t+1}) under the committed model M, with
the v1.1 raw-code likelihood.  Standardised with mu_s, sd_s from ``std_n``
held-out source transitions: e_t = (s_t - mu_s) / sd_s.  CUSUM
C_t = max(0, C_{t-1} + e_t - k), k = 0.5; alarm when C_t > h.  On alarm the
CUSUM state resets to 0 and no new alarm is raised while an episode is open.
"""
import torch

from . import config, lens, world


class Auditor:
    """Per-run CUSUM detector.  ``h`` is loaded from the frozen calibration."""

    def __init__(self, mu_s, sd_s, h, k=0.5):
        self.mu_s = mu_s
        self.sd_s = sd_s
        self.h = h
        self.k = k
        self.C = 0.0
        self.episode_open = False

    def reset(self):
        self.C = 0.0

    def surprise(self, model_lens, model_ledger, z, a, zp):
        """Surprise of a single transition under the committed model M."""
        with torch.no_grad():
            nll = lens.raw_nll(model_lens, model_ledger,
                               z[None], a[None], zp[None])[0]
        return float(nll)

    def standardise(self, s_t):
        return (s_t - self.mu_s) / self.sd_s

    def update(self, s_t):
        """Return C_t after feeding one surprise value (no episode open)."""
        e = self.standardise(s_t)
        self.C = max(0.0, self.C + e - self.k)
        return self.C

    def alarmed(self):
        return self.C > self.h


def compute_surprise_stats(cfg, renderer, enc, source_lens, source_ledger):
    """mu_s, sd_s of surprise on ``std_n`` held-out source transitions.

    Uses the named ``audit_std`` generator (seed + audit_std_seed_offset).
    """
    g = torch.Generator().manual_seed(config.stream_seed(cfg, "audit_std"))
    n = cfg["audit"]["std_n"]
    s = world.sample_states(n, g)
    a = world.sample_actions(n, g)
    sp = world.step(s, a, "base", generator=g, sigma_s=cfg["world"]["sigma_s"],
                    world=cfg["world"]["flow"], g=cfg["world"]["g"],
                    amp=cfg["world"]["flow_amp"], patch_push=cfg["world"]["patch_push"])
    z = enc(renderer(s, "base"))
    zp = enc(renderer(sp, "base"))
    with torch.no_grad():
        nll = lens.raw_nll(source_lens, source_ledger, z, a, zp)
    mu_s = float(nll.mean())
    sd_s = float(nll.std(unbiased=True))
    return mu_s, sd_s
