"""Ledger dynamics model (spec 5.4).

Forgetting-free, closed-form dynamics model on local sparse features, ported
from ``pilots_2026-12-07/release2.py`` but with float64 G, Y and a cached
Cholesky factor.  All operations are exact (no gradient training).
"""
import math

import torch

from . import world


def select_centres(codes, N0, generator):
    """Uniform random subset of ``codes`` to use as the initial active centres."""
    idx = torch.randperm(codes.shape[0], generator=generator)[:N0]
    return codes[idx]


def compute_bandwidth(centres, n_query, k, generator):
    """bw = mean squared distance from ``n_query`` random centres to their
    ``k`` nearest *other* active centres (excluding self)."""
    n = centres.shape[0]
    qidx = torch.randperm(n, generator=generator)[:n_query]
    q = centres[qidx]
    d2 = torch.cdist(q, centres) ** 2
    # k+1 nearest includes self (distance 0); drop it.
    vals = d2.topk(k + 1, largest=False).values[:, 1:]
    return float(vals.mean())


class Ledger:
    def __init__(self, D, N_max, N0, k, alpha, centres, bw, familiarity_temp=0.5):
        self.D = D
        self.N_max = N_max
        self.N0 = N0
        self.k = k
        self.alpha = float(alpha)
        self.F = 3 * N_max
        self.bw = float(bw)
        self.familiarity_temp = float(familiarity_temp)
        assert centres.shape[0] == N0, "centres must hold exactly N0 codes"
        self.centres = torch.zeros(N_max, D, dtype=torch.float32)
        self.centres[:N0] = centres.to(torch.float32)
        self.active = torch.zeros(N_max, dtype=torch.bool)
        self.active[:N0] = True
        self.G = torch.zeros(self.F, self.F, dtype=torch.float64)
        self.Y = torch.zeros(self.F, self.D, dtype=torch.float64)
        self.W = torch.zeros(self.F, self.D, dtype=torch.float64)
        self._chol = None
        # calibrated statistics (set by fit_stats)
        self.sigma0_sq = None
        self.sigma_d_sq = None   # (D,) per-dim residual variance (V1)
        self.s_d_sq = None       # (D,) per-dim displacement variance (V1)
        self.tau95 = None
        self.kappa_min = None

    # ------------------------------------------------------------------ #
    # features
    # ------------------------------------------------------------------ #
    def feats(self, u, a):
        """phi(u, a) = [r; r * a1; r * a2] in R^F, with r the top-k softmax
        RBF weights over active centres (inactive slots get 0)."""
        u = torch.as_tensor(u, dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.float32)
        active_idx = self.active.nonzero(as_tuple=False).flatten()
        C = self.centres[active_idx]
        d2 = torch.cdist(u, C) ** 2
        v, i = (-d2).topk(self.k, dim=-1)  # k smallest distances
        w = torch.softmax(v / self.bw, dim=-1)
        base = torch.zeros(u.shape[0], self.N_max, dtype=u.dtype, device=u.device)
        gi = active_idx[i]
        base.scatter_(1, gi, w)
        return torch.cat([base, base * a[:, :1], base * a[:, 1:2]], dim=1)

    def predict(self, u, a):
        """delta_hat = W^T phi(u, a).  Differentiable w.r.t. u (through the
        softmax weights); the top-k index selection is constant."""
        phi = self.feats(u, a)
        return (phi.to(torch.float64) @ self.W).to(phi.dtype)

    def _feats_sparse(self, u, a):
        """Sparse top-k representation of the RBF features.

        Returns ``(gi, w, coeffs)``: ``gi`` (B, k) global centre indices,
        ``w`` (B, k) softmax weights, ``coeffs`` (B, 3) = [1, a1, a2].
        ``phi = [r; r a1; r a2]`` with r reconstructed from (gi, w).
        """
        u = torch.as_tensor(u, dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.float32)
        active_idx = self.active.nonzero(as_tuple=False).flatten()
        C = self.centres[active_idx]
        d2 = torch.cdist(u, C) ** 2
        v, i = (-d2).topk(self.k, dim=-1)
        w = torch.softmax(v / self.bw, dim=-1)
        gi = active_idx[i]
        coeffs = torch.stack([torch.ones_like(a[:, 0]), a[:, 0], a[:, 1]], dim=1)
        return gi, w, coeffs

    # ------------------------------------------------------------------ #
    # familiarity (V2): unnormalised kernel mass
    # ------------------------------------------------------------------ #
    def kernel_mass(self, u):
        """kappa(u) = sum over the k nearest active centres of
        exp(-||u - c_j||^2 / bw).  This is the *unnormalised* kernel mass
        (V2); the softmax renormalisation of the features is deliberately
        not applied here."""
        u = torch.as_tensor(u, dtype=torch.float32)
        active_idx = self.active.nonzero(as_tuple=False).flatten()
        C = self.centres[active_idx]
        d2 = torch.cdist(u, C) ** 2
        v, _ = (-d2).topk(self.k, dim=-1)
        return torch.exp(v / self.bw).sum(-1)

    def log_kernel_mass(self, u):
        """log kappa(u) = logsumexp over the k nearest active centres of
        -||u - c_j||^2 / bw (numerically stable; mathematically identical to
        log(sum exp(-d^2/bw))).  The top-k index selection is constant."""
        u = torch.as_tensor(u, dtype=torch.float32)
        active_idx = self.active.nonzero(as_tuple=False).flatten()
        C = self.centres[active_idx]
        d2 = torch.cdist(u, C) ** 2
        v, _ = (-d2).topk(self.k, dim=-1)
        return torch.logsumexp(v / self.bw, dim=-1)

    def familiarity(self, u):
        """w(u) = sigmoid((log kappa(u) - log kappa_min) / temp)."""
        log_kappa = self.log_kernel_mass(u)
        return torch.sigmoid(
            (log_kappa - math.log(self.kappa_min)) / self.familiarity_temp
        )

    # ------------------------------------------------------------------ #
    # statistics maintenance
    # ------------------------------------------------------------------ #
    def _slot_feat_ids(self, slots):
        slots = torch.as_tensor(list(slots), dtype=torch.long)
        return torch.cat([slots, self.N_max + slots, 2 * self.N_max + slots])

    @torch.no_grad()
    def add(self, U, A, Up, chunk=4096):
        """Accumulate transitions (U, A, U') into G and Y (float64).

        Exploits the sparsity of phi (k nonzeros per centre block).  The result
        is G += sum phi phi^T, Y += sum phi (u' - u)^T, with the same float32
        feature products as the dense path (accumulation is float64).
        """
        U = torch.as_tensor(U, dtype=torch.float32)
        A = torch.as_tensor(A, dtype=torch.float32)
        Up = torch.as_tensor(Up, dtype=torch.float32)
        N = self.N_max
        for j in range(0, U.shape[0], chunk):
            u = U[j:j + chunk]
            a = A[j:j + chunk]
            up = Up[j:j + chunk]
            gi, w, coeffs = self._feats_sparse(u, a)
            b = u.shape[0]
            # r_p * coeff_i, in float32 (as the dense phi), then float64
            rcoef = (w[:, :, None] * coeffs[:, None, :]).to(torch.float64)  # (b, k, 3)
            du = (up - u).to(torch.float64)

            # Y += phi^T du
            du_rep = du.repeat_interleave(self.k, dim=0)  # (b*k, D)
            for i in range(3):
                idx = (gi + i * N).reshape(-1)
                self.Y.index_add_(0, idx, rcoef[:, :, i].reshape(-1)[:, None] * du_rep)

            # G += phi^T phi
            for i in range(3):
                gi_i = (gi + i * N).reshape(b, 1, self.k).expand(b, self.k, self.k).reshape(-1)
                for j2 in range(3):
                    gi_j = (gi + j2 * N).reshape(b, self.k, 1).expand(b, self.k, self.k).reshape(-1)
                    vals = (rcoef[:, :, i:i + 1] * rcoef[:, :, j2:j2 + 1].transpose(1, 2)).reshape(-1)
                    self.G.index_put_((gi_i, gi_j), vals, accumulate=True)
        self._chol = None

    @torch.no_grad()
    def release(self, slots):
        """Zero the rows/columns of G and rows of Y for the three feature
        blocks of each centre in ``slots``."""
        ids = self._slot_feat_ids(slots)
        self.G.index_fill_(0, ids, 0.0)
        self.G.index_fill_(1, ids, 0.0)
        self.Y.index_fill_(0, ids, 0.0)
        self._chol = None

    @torch.no_grad()
    def grow(self, codes, cap=256):
        """Activate new centre slots at ``codes`` (up to ``cap``), returning
        the newly activated slot ids."""
        codes = torch.as_tensor(codes, dtype=torch.float32)
        n_free = int((~self.active).sum())
        n = min(codes.shape[0], int(cap), n_free)
        if n == 0:
            return torch.tensor([], dtype=torch.long)
        free_idx = (~self.active).nonzero(as_tuple=False).flatten()[:n]
        self.centres[free_idx] = codes[:n]
        self.active[free_idx] = True
        self._chol = None
        return free_idx

    # ------------------------------------------------------------------ #
    # solve / variance
    # ------------------------------------------------------------------ #
    def cholesky(self):
        """Cached Cholesky factor of (G + alpha I)."""
        if self._chol is None:
            A = self.G + self.alpha * torch.eye(self.F, dtype=torch.float64)
            self._chol = torch.linalg.cholesky(A)
        return self._chol

    @torch.no_grad()
    def solve(self):
        """W = (G + alpha I)^-1 Y, using the cached Cholesky factor L (A = L L^T)."""
        L = self.cholesky()
        Z = torch.linalg.solve_triangular(L, self.Y, upper=False)
        self.W = torch.linalg.solve_triangular(L.T, Z, upper=True)
        return self.W

    def variance(self, u, a, exact=False):
        """Predictive variance (scalar per transition).

        Diagonal approximation: v = sigma0^2 (1 + sum_j phi_j^2 / (G_jj + alpha)).
        Exact (Cholesky):        v = sigma0^2 (1 + phi^T (G + alpha I)^-1 phi).
        The variance is returned detached (treated as a fixed per-step weight).
        """
        phi = self.feats(u, a)
        phi64 = phi.detach().to(torch.float64)
        if not exact:
            denom = self.G.diagonal() + self.alpha
            lever = (phi64 ** 2 / denom).sum(-1)
        else:
            L = self.cholesky()
            Ln = torch.linalg.solve_triangular(L, phi64.T, upper=False)
            lever = (Ln ** 2).sum(0)
        return self.sigma0_sq * (1.0 + lever)

    # ------------------------------------------------------------------ #
    # calibration on held-out source
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def fit_stats(self, U, A, Up):
        """Calibrate the likelihood statistics on held-out transitions.

        - ``sigma0_sq``: scalar mean squared residual (used by the v1.0 variance).
        - ``sigma_d_sq``: per-dimension variance of one-step residuals (V1).
        - ``s_d_sq``: per-dimension variance of source displacements z'-z (V1).
        - ``tau95``: 95th percentile of squared residual norm (release flag).
        - ``kappa_min``: 5th percentile of the V2 kernel mass over held-out codes.
        """
        U = torch.as_tensor(U, dtype=torch.float32)
        A = torch.as_tensor(A, dtype=torch.float32)
        Up = torch.as_tensor(Up, dtype=torch.float32)
        pred = self.predict(U, A)
        resid = Up - U - pred
        sq = resid ** 2
        self.sigma0_sq = float(sq.mean())
        self.sigma_d_sq = sq.mean(0).to(torch.float32)
        disp = Up - U
        self.s_d_sq = (disp ** 2).mean(0).to(torch.float32)
        self.tau95 = float(torch.quantile(sq.sum(-1), 0.95))
        kappa = self.kernel_mass(U)
        self.kappa_min = float(torch.quantile(kappa, 0.05))

    # ------------------------------------------------------------------ #
    # reversible rows (for the library)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def snapshot_rows(self, slots):
        """Save full-length G rows and Y rows for the three blocks of each slot."""
        ids = self._slot_feat_ids(slots)
        return self.G[ids].clone(), self.Y[ids].clone()

    @torch.no_grad()
    def restore_rows(self, slots, saved):
        """Restore saved G rows (and symmetric columns) and Y rows."""
        saved_G, saved_Y = saved
        ids = self._slot_feat_ids(slots)
        self.G[ids] = saved_G.to(torch.float64)
        self.G[:, ids] = saved_G.to(torch.float64).T
        self.Y[ids] = saved_Y.to(torch.float64)
        self._chol = None


def build_source_ledger(cfg, renderer, encoder):
    """Build the source ledger (identity lens) per spec 5.4.

    ``renderer`` maps (s, c) -> o; ``encoder`` maps o -> z.  ``cfg`` supplies
    the ledger/world parameters.  Returns the fitted ``Ledger``.
    """
    from . import config as _config

    wcfg = cfg["world"]
    lcfg = cfg["ledger"]
    g = torch.Generator().manual_seed(_config.stream_seed(cfg, "source"))

    n_total = lcfg["source_n"] + lcfg["holdout_n"]
    s = world.sample_states(n_total, g)
    a = world.sample_actions(n_total, g)
    sp = world.step(s, a, "base", generator=g, sigma_s=wcfg["sigma_s"], world=wcfg["flow"],
                    g=wcfg["g"], amp=wcfg["flow_amp"])
    z = encoder(renderer(s, "base"))
    zp = encoder(renderer(sp, "base"))

    centres = select_centres(z[:lcfg["source_n"]], lcfg["N0"], g)
    bw = compute_bandwidth(centres, lcfg["bw_query"], lcfg["k"], g)
    led = Ledger(lcfg["D"], lcfg["N_max"], lcfg["N0"], lcfg["k"], lcfg["alpha"], centres, bw,
                 familiarity_temp=lcfg["familiarity_temp"])
    led.add(z[:lcfg["source_n"]], a[:lcfg["source_n"]], zp[:lcfg["source_n"]])
    led.solve()
    led.fit_stats(z[lcfg["source_n"]:], a[lcfg["source_n"]:], zp[lcfg["source_n"]:])
    return led
