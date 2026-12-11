"""Frozen encoder (spec 5.3).

z = E(o) = tanh(W2 tanh(W1 o + b1)), with W1, W2 in R^{64x64} ~ N(0, 1/64) * 1.5
(i.e. std 1.5/sqrt(D)) and b1 ~ N(0, 0.1^2).  Drawn once per seed from
``encoder_seed = 1000 + seed``.  Never updated.
"""
import math

import torch


class Encoder:
    def __init__(self, seed, D=64):
        self.D = D
        g = torch.Generator().manual_seed(int(1000 + seed))
        std = 1.5 / math.sqrt(D)
        self.W1 = torch.randn(D, D, generator=g) * std
        self.W2 = torch.randn(D, D, generator=g) * std
        self.b1 = torch.randn(D, generator=g) * 0.1

    def __call__(self, o):
        h = torch.tanh(o @ self.W1.T + self.b1)
        return torch.tanh(h @ self.W2.T)
