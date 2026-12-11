"""Rendering and appearance contexts (spec 5.2).

Base rendering o = tanh(W_r s + b_r), W_r in R^{64x2} ~ N(0, 2.5^2),
b_r in R^64 ~ N(0, 0.5^2).  Appearance contexts (c) are drawn once per seed
from ``render_seed = seed``.
"""
import torch

from . import world


def _random_derangement(n, generator):
    """Uniformly random derangement of {0, ..., n-1} (rejection sampling)."""
    if n < 2:
        raise ValueError("derangement requires n >= 2")
    while True:
        p = torch.randperm(n, generator=generator)
        if bool((p != torch.arange(n)).all()):
            return p


class Renderer:
    def __init__(self, seed, D=64, chanperm_frac=0.3):
        self.D = D
        g = torch.Generator().manual_seed(int(seed))
        self.W_r = torch.randn(D, 2, generator=g) * 2.5
        self.b_r = torch.randn(D, generator=g) * 0.5
        # lighting (global): gamma_i ~ U[0.7, 1.3], delta_i ~ N(0, 0.3^2)
        self.gamma = torch.rand(D, generator=g) * 0.6 + 0.7
        self.delta = torch.randn(D, generator=g) * 0.3
        # chanperm (global): derangement of a random 30% of channels
        nperm = int(round(chanperm_frac * D))
        subset = torch.randperm(D, generator=g)[:nperm]
        d = _random_derangement(nperm, generator=g)
        self.perm = torch.arange(D)
        for k in range(nperm):
            self.perm[subset[k]] = subset[d[k]]
        # repaint (local): Delta_P ~ N(0, 0.8^2)^64
        self.DeltaP = torch.randn(D, generator=g) * 0.8
        # mirror (symmetric world only): M = diag(-1, 1)
        self.M = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    def base(self, s):
        """o = tanh(W_r s + b_r)."""
        return torch.tanh(s @ self.W_r.T + self.b_r)

    def __call__(self, s, c="base", sigma_scale=0.05):
        s = torch.as_tensor(s, dtype=torch.float32)
        if c == "base":
            return self.base(s)
        if c == "lighting":
            return torch.tanh(self.gamma * (s @ self.W_r.T + self.b_r) + self.delta)
        if c == "chanperm":
            return self.base(s)[..., self.perm]
        if c == "repaint":
            w = torch.sigmoid(world.dist_in(s) / sigma_scale)
            return torch.tanh(s @ self.W_r.T + self.b_r + w[..., None] * self.DeltaP)
        if c == "mirror":
            return self.base(s @ self.M.T)
        raise ValueError(f"unknown appearance context {c!r}")
