"""T3 (V4): anti-collapse. T3a no-shift, T3b v1.0 negative control, T3c C1."""
import torch

from a08_oll import lens, world


def _source_buffer(cfg, renderer, enc, n, seed):
    g = torch.Generator().manual_seed(seed)
    s = world.sample_states(n, g)
    a = world.sample_actions(n, g)
    sp = world.step(s, a, "base", generator=g, sigma_s=cfg["world"]["sigma_s"])
    return g, enc(renderer(s, "base")), a, enc(renderer(sp, "base"))


def _c1_buffer(cfg, renderer, enc, n, seed):
    g = torch.Generator().manual_seed(seed)
    s = world.sample_states(n, g)
    a = world.sample_actions(n, g)
    sp = world.step(s, a, "patch_reverse", generator=g, sigma_s=cfg["world"]["sigma_s"])
    return enc(renderer(s, "base")), a, enc(renderer(sp, "base"))


def _fit_v11(led, z, a, zp, cfg, seed):
    D = cfg["ledger"]["D"]
    l = lens.Lens(D=D, r=cfg["lens"]["r"], generator=torch.Generator().manual_seed(seed),
                  Q_std=cfg["lens"]["Q_std"], det_floor=cfg["lens"]["det_floor"])
    out = lens.fit_lens(led, l, z, a, zp, steps=cfg["lens"]["steps_cold"],
                        lr=cfg["lens"]["lr"], lambda_theta=cfg["lens"]["lambda_theta"])
    assert out is not None
    return l


def _fit_v10(led, z, a, zp, cfg, seed):
    D = cfg["ledger"]["D"]
    l = lens.Lens(D=D, r=cfg["lens"]["r"], generator=torch.Generator().manual_seed(seed),
                  Q_std=cfg["lens"]["Q_std"], det_floor=cfg["lens"]["det_floor"])
    out = lens.fit_lens(led, l, z, a, zp, steps=cfg["lens"]["steps_cold"],
                        lr=cfg["lens"]["lr"], lambda_theta=cfg["lens"]["lambda_theta"],
                        v1_0=True)
    return l, out


def test_t3a_no_shift(cfg, renderer, enc, source):
    led = source
    g, z, a, zp = _source_buffer(cfg, renderer, enc, 256, 888)
    l = _fit_v11(led, z, a, zp, cfg, 1)
    det = l.detJ.item()

    # lens raw MSE vs identity on held-out source transitions
    n2 = 1000
    s2 = world.sample_states(n2, g)
    a2 = world.sample_actions(n2, g)
    sp2 = world.step(s2, a2, "base", generator=g, sigma_s=cfg["world"]["sigma_s"])
    z2 = enc(renderer(s2, "base"))
    zp2 = enc(renderer(sp2, "base"))
    mse_identity = ((led.predict(z2, a2) + z2 - zp2) ** 2).sum(-1).mean().item()
    mse_lens = ((lens.raw_prediction(l, led, z2, a2) - zp2) ** 2).sum(-1).mean().item()

    print(f"T3a det J = {det:.4f} (criterion in [0.8, 1.25]); "
          f"raw MSE lens={mse_lens:.4f} identity={mse_identity:.4f} "
          f"(lens <= 1.05 x identity)")
    assert 0.8 <= det <= 1.25
    assert mse_lens <= 1.05 * mse_identity


def test_t3b_v10_negative_control(cfg, renderer, enc, source):
    led = source
    # no-shift buffer -> expansion
    _, z, a, zp = _source_buffer(cfg, renderer, enc, 256, 888)
    l1, out1 = _fit_v10(led, z, a, zp, cfg, 1)
    det1 = l1.detJ.item() if out1 is not None else float("nan")
    # C1 buffer -> collapse
    zc, ac, zpc = _c1_buffer(cfg, renderer, enc, 256, 888)
    l2, out2 = _fit_v10(led, zc, ac, zpc, cfg, 1)
    det2 = l2.detJ.item() if out2 is not None else float("nan")

    print(f"T3b v1.0 no-shift det J = {det1:.4f} (criterion: expansion > 1.25)")
    print(f"T3b v1.0 C1 det J = {det2:.4f} (criterion: collapse < 0.1)")
    assert out1 is not None
    assert det1 > 1.25
    assert det2 < 0.1


def test_t3c_c1_no_collapse(cfg, renderer, enc, source):
    led = source
    z, a, zp = _c1_buffer(cfg, renderer, enc, 256, 888)
    l = _fit_v11(led, z, a, zp, cfg, 1)
    det = l.detJ.item()
    print(f"T3c C1 det J = {det:.4f} (criterion: > 0.1)")
    assert det > 0.1
