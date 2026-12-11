"""Lens and per-transition likelihood (spec 5.5, 5.6; Amendment v1.1 V1).

L_theta(z) = z + P Q^T z + b, with P, Q in R^{D x r} (r = 8) and b in R^D.
The linear part is A = I + P Q^T; det A = det(I_r + Q^T P) (matrix determinant
lemma).

V1 (default, v1.1).  Every hypothesis is scored as a predictive model of the
**raw** next code, with noise defined in raw code space:

  prediction   zhat' = z + A^-1 delta_hat(A z + b, a)      (Woodbury inverse)
  covariance   Sigma(z) = diag(sigma_d^2 + (1 - w(u)) s_d^2),  u = A z + b
  score        log N(z'; zhat', Sigma(z)).  No log-det term.

The lens fit minimises -mean_B score + lambda_theta ||theta||^2.  Gradients flow
through the RBF weights, the Woodbury inverse and the familiarity weight w(u)
in the covariance; the top-k index selection is constant per step.

The v1.0 canonical-space objective (isotropic variance + log-det) is kept behind
``v1_0=True`` for the T3b / A1 negative control only.
"""
import math

import torch


class Lens(torch.nn.Module):
    def __init__(self, D=64, r=8, generator=None, Q_std=0.01, det_floor=1e-6):
        super().__init__()
        self.D = D
        self.r = r
        self.Q_std = float(Q_std)
        self.det_floor = float(det_floor)
        self.P = torch.nn.Parameter(torch.zeros(D, r))
        self.b = torch.nn.Parameter(torch.zeros(D))
        if generator is not None:
            Q = torch.randn(D, r, generator=generator) * self.Q_std
        else:
            Q = torch.randn(D, r) * self.Q_std
        self.Q = torch.nn.Parameter(Q)

    def forward(self, z):
        """L(z) = z + P (Q^T z) + b = A z + b."""
        return z + (z @ self.Q) @ self.P.T + self.b

    def jacobian(self):
        """Return (det J, log|det J|) via the matrix determinant lemma."""
        M = torch.eye(self.r, dtype=self.Q.dtype, device=self.Q.device) + self.Q.T @ self.P
        det = torch.linalg.det(M)
        return det, torch.log(torch.abs(det))

    @property
    def detJ(self):
        return self.jacobian()[0]


def apply_A_inverse(lens, x):
    """A^-1 x = x - P (I_r + Q^T P)^-1 Q^T x (Woodbury), A = I + P Q^T.

    ``x`` has shape (B, D).  For an identity lens (P = 0) this returns x.
    """
    r = lens.r
    M = torch.eye(r, dtype=lens.Q.dtype, device=lens.Q.device) + lens.Q.T @ lens.P
    Qt_xT = lens.Q.T @ x.T            # (r, B)
    y = torch.linalg.solve(M, Qt_xT)  # (r, B)
    return x - (lens.P @ y).T         # (B, D)


def raw_covariance(ledger, u):
    """Sigma(z) = diag(sigma_d^2 + (1 - w(u)) s_d^2) at canonical code u.

    The familiarity weight w(u) depends on u = A z + b, so the gradient must
    flow through it (and therefore through kappa) during the lens fit.  Only
    the held-out calibration statistics sigma_d^2 and s_d^2 are fixed.
    """
    w = ledger.familiarity(u)                   # (B,), differentiable in u
    sigma_d = ledger.sigma_d_sq                 # (D,)
    s_d = ledger.s_d_sq                         # (D,)
    return (sigma_d + (1.0 - w).unsqueeze(-1) * s_d).to(u.dtype)  # (B, D)


def raw_prediction(lens, ledger, z, a):
    """zhat' = z + A^-1 delta_hat(A z + b, a)."""
    u = lens(z)
    delta = ledger.predict(u, a)
    return z + apply_A_inverse(lens, delta)


def raw_nll(lens, ledger, z, a, zp):
    """Negative log-density of (z, a, z') under the raw-code model (V1).

    Returns a per-transition tensor (B,); the mean is the score to minimise.
    """
    u = lens(z)
    delta = ledger.predict(u, a)
    zhat = z + apply_A_inverse(lens, delta)
    sigma2 = raw_covariance(ledger, u)          # (B, D), flows gradient through w(u)
    resid2 = (zp - zhat) ** 2
    per_dim = math.log(2.0 * math.pi) + torch.log(sigma2) + resid2 / sigma2
    return 0.5 * per_dim.sum(-1)


def fit_lens(ledger, lens, z, a, zp, steps=300, lr=3e-3, lambda_theta=1e-4,
             v1_0=False):
    """Dynamics-anchored lens fit on buffer B = (z, a, z') (spec 5.5, V1).

    ``v1_0=False`` (default): minimise -mean_B raw_nll + lambda_theta ||theta||^2
    (raw code-space likelihood, no log-det).  ``v1_0=True``: the v1.0
    canonical-space objective (isotropic variance + log-det), negative control.
    """
    if v1_0:
        return _fit_lens_v10(ledger, lens, z, a, zp, steps, lr, lambda_theta)

    opt = torch.optim.Adam(lens.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        nll = raw_nll(lens, ledger, z, a, zp)
        loss = nll.mean()
        reg = torch.stack([(p ** 2).sum() for p in lens.parameters()]).sum()
        loss = loss + lambda_theta * reg
        loss.backward()
        opt.step()
    return lens


def _fit_lens_v10(ledger, lens, z, a, zp, steps, lr, lambda_theta):
    """v1.0 objective (negative control): isotropic canonical-space Gaussian
    with log-det.  Returns ``None`` if the lens becomes invalid (det <= det_floor)."""
    D = lens.D
    opt = torch.optim.Adam(lens.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        u = lens(z)
        up = lens(zp)
        delta = ledger.predict(u, a)
        resid = up - u - delta
        v = ledger.variance(u, a)  # detached
        nll = 0.5 * (D * math.log(2.0 * math.pi) + D * torch.log(v)
                     + (resid ** 2).sum(-1) / v)
        loss = nll.mean()
        det, logdet = lens.jacobian()
        if det <= lens.det_floor:
            return None
        loss = loss - logdet
        reg = torch.stack([(p ** 2).sum() for p in lens.parameters()]).sum()
        loss = loss + lambda_theta * reg
        loss.backward()
        opt.step()
    return lens


def transition_log_likelihood(lens, ledger, z, a, zp):
    """v1.0 transition log-density (kept for the A1 negative control).

    log N(Lz'; Lz + delta_hat(Lz, a), v(Lz, a) I) + log|det J|, or ``None`` if
    the lens is invalid (det <= det_floor)."""
    det, logdet = lens.jacobian()
    if det <= lens.det_floor:
        return None
    D = lens.D
    u = lens(z)
    up = lens(zp)
    delta = ledger.predict(u, a)
    v = ledger.variance(u, a)
    resid = up - u - delta
    logp = -0.5 * (D * math.log(2.0 * math.pi) + D * torch.log(v)
                   + (resid ** 2).sum(-1) / v)
    return logp + logdet
