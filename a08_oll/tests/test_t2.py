"""T2 (V3): lens recovery on a synthetic code-space shift (spec V3).

Criterion: on 2,000 held-out shifted transitions, the fitted lens's raw
one-step MSE must be <= 1.1x that of the true inverse lens, and planning must
be within 5% of pre-change.  Map error is reported as a diagnostic only.
"""
import torch

from a08_oll import lens, world


def _make_shift(g, D, rank=4, norm=0.3, b_std=0.1):
    U = torch.randn(D, rank, generator=g)
    V = torch.randn(D, rank, generator=g)
    M = U @ V.T
    s = torch.linalg.svdvals(M)[0]
    M = M * (norm / s)
    A = torch.eye(D) + M
    b = torch.randn(D, generator=g) * b_std
    return A, b


def _plan_mean(cfg, renderer, enc, led, l, shift, n_ep, base_seed):
    D = cfg["ledger"]["D"]
    NC, H = 64, 8
    dists = []
    for ep in range(n_ep):
        g = torch.Generator().manual_seed(base_seed + ep)
        s0 = world.sample_states(1, g)
        sg = world.sample_states(1, g)
        cand = torch.rand(NC, H, 2, generator=g) * 2 - 1
        z0 = enc(renderer(s0, "base"))
        zg = enc(renderer(sg, "base"))
        if shift is not None:
            A, b = shift
            z0 = z0 @ A.T + b
            zg = zg @ A.T + b
        u0 = l(z0) if l is not None else z0
        ug = l(zg) if l is not None else zg
        u = u0.expand(NC, D).clone()
        for t in range(H):
            u = u + led.predict(u, cand[:, t, :])
        score = ((u - ug) ** 2).sum(-1)
        best = cand[score.argmin()]
        s = s0.clone()
        for t in range(H):
            s = world.step(s, best[t:t + 1], "base", generator=g,
                           sigma_s=cfg["world"]["sigma_s"])
        dists.append((s - sg).norm(dim=-1).item())
    return float(sum(dists) / len(dists))


def test_lens_recovery(cfg, renderer, enc, source):
    led = source
    D = cfg["ledger"]["D"]
    g = torch.Generator().manual_seed(777)

    A, b = _make_shift(g, D)

    # buffer: 256 source transitions, codes shifted by z -> A z + b
    n_buf = 256
    s = world.sample_states(n_buf, g)
    a = world.sample_actions(n_buf, g)
    sp = world.step(s, a, "base", generator=g, sigma_s=cfg["world"]["sigma_s"])
    z = enc(renderer(s, "base"))
    zp = enc(renderer(sp, "base"))
    zs = z @ A.T + b
    zps = zp @ A.T + b

    l = lens.Lens(D=D, r=cfg["lens"]["r"],
                  generator=torch.Generator().manual_seed(999),
                  Q_std=cfg["lens"]["Q_std"], det_floor=cfg["lens"]["det_floor"])
    out = lens.fit_lens(led, l, zs, a, zps, steps=cfg["lens"]["steps_cold"],
                        lr=cfg["lens"]["lr"], lambda_theta=cfg["lens"]["lambda_theta"])
    assert out is not None, "lens fit produced an invalid lens"

    # held-out shifted transitions (2,000) for the raw one-step MSE criterion
    n_hold = 2000
    s2 = world.sample_states(n_hold, g)
    a2 = world.sample_actions(n_hold, g)
    sp2 = world.step(s2, a2, "base", generator=g, sigma_s=cfg["world"]["sigma_s"])
    z2 = enc(renderer(s2, "base"))
    zp2 = enc(renderer(sp2, "base"))
    z2s = z2 @ A.T + b
    z2ps = zp2 @ A.T + b

    # true inverse lens: map shifted -> original, predict, shift back
    Ainv = torch.linalg.inv(A)
    z_orig = (z2s - b) @ Ainv.T
    delta_true = led.predict(z_orig, a2)
    zhat_true = z2s + delta_true @ A.T
    mse_true = ((z2ps - zhat_true) ** 2).sum(-1).mean().item()

    zhat_fit = lens.raw_prediction(l, led, z2s, a2)
    mse_fit = ((z2ps - zhat_fit) ** 2).sum(-1).mean().item()

    # map error (diagnostic only)
    rec = l(z2s)
    rel = ((rec - z_orig).norm(dim=-1) / z_orig.norm(dim=-1)).mean().item()

    # planning within 5% of pre-change
    d_pre = _plan_mean(cfg, renderer, enc, led, None, None, 50, 99999)
    d_post = _plan_mean(cfg, renderer, enc, led, l, (A, b), 50, 99999)

    print(f"T2 raw MSE fitted={mse_fit:.4f} true={mse_true:.4f} "
          f"(criterion: fitted <= 1.1 x true)")
    print(f"T2 map error (diagnostic) = {rel:.4f}")
    print(f"T2 planning d_pre={d_pre:.4f} d_post={d_post:.4f} (d_post <= 1.05 d_pre)")

    assert mse_fit <= 1.1 * mse_true
    assert d_post <= 1.05 * d_pre
