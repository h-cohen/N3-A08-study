"""T6' (V2): AUROC of kappa for separating held-out source codes from codes
rendered in the `lighting` context, must be >= 0.95."""
import numpy as np
import torch

from a08_oll import world


def _auroc(pos_scores, neg_scores):
    """AUROC of ``pos_scores`` (should be higher) vs ``neg_scores`` (lower)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    auc = ((neg[None, :] < pos[:, None]).sum()
           + 0.5 * (neg[None, :] == pos[:, None]).sum())
    return float(auc / (pos.size * neg.size))


def test_kappa_separates_lighting(source, cfg, renderer, enc):
    led = source
    g = torch.Generator().manual_seed(414141)
    n = 1000
    s = world.sample_states(n, g)
    kappa_src = led.kernel_mass(enc(renderer(s, "base")))
    kappa_light = led.kernel_mass(enc(renderer(s, "lighting")))

    auroc = _auroc(kappa_src, kappa_light)
    below = float((kappa_light < led.kappa_min).float().mean())
    print(f"T6' AUROC(kappa: source vs lighting) = {auroc:.4f} (criterion >= 0.95)")
    print(f"T6' lighting codes below kappa_min: {below:.3f}")
    assert auroc >= 0.95
