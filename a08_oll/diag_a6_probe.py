"""Temporary probe: characterize A6 nonlinear-lens invertibility (dev seed 0).

Fits the A6 lens (z + MLP(z)) on each condition's buffer (in the same order as
t9_attribution) and reports the MLP Lipschitz bound (||W2||_2 * ||W1||_2) and
the fixed-point residual max |L(x) - y| at several iteration counts, on the
actual scoring data, to decide whether the inverse merely converges slowly or
genuinely fails (non-contractive).
"""
import torch

torch.set_num_threads(1)

from a08_oll import config, encoder, ledger, render
from a08_oll.diag_capacity import NonlinearLens, fit_lens_nonlinear
from a08_oll.t9_attribution import CONDITIONS, sample_stream


def spectral(W):
    return torch.linalg.svdvals(W.detach())[0].item()


def main():
    cfg = config.load_config()
    seed = 0
    c = dict(cfg)
    c["seed"] = seed
    renderer = render.Renderer(c["seed"], D=c["render"]["D"],
                               chanperm_frac=c["render"]["chanperm_frac"])
    enc = encoder.Encoder(c["seed"], D=c["encoder"]["D"])
    source = ledger.build_source_ledger(c, renderer, enc)
    g_buf = torch.Generator().manual_seed(config.stream_seed(c, "test_extra"))
    g_score = torch.Generator().manual_seed(config.stream_seed(c, "test_extra") + 1)

    for (cond, cctx, dctx, gt) in CONDITIONS:
        z_buf, a_buf, zp_buf, _ = sample_stream(256, c, renderer, enc, cctx, dctx,
                                                0.3, g_buf)
        z_score, a_score, zp_score, _ = sample_stream(2000, c, renderer, enc,
                                                      cctx, dctx, 0.3, g_score)
        l = NonlinearLens(D=64, hidden=64,
                          generator=torch.Generator().manual_seed(seed * 100 + 1))
        l = fit_lens_nonlinear(source, l, z_buf, a_buf, zp_buf,
                               steps=c["lens"]["steps_cold"], lr=c["lens"]["lr"],
                               lambda_theta=c["lens"]["lambda_theta"], n_iter=50)
        s1 = spectral(l.net[0].weight)
        s2 = spectral(l.net[2].weight)
        lip = s1 * s2
        u = l(z_score)
        delta = source.predict(u, a_score)
        y = u + delta
        traj = []
        with torch.no_grad():
            x = y
            for it in range(1, 1001):
                x = y - l.net(x)
                if it in (10, 50, 100, 200, 500, 1000):
                    traj.append((it, (x + l.net(x) - y).abs().max().item()))
        print(f"{cond}: lip_bound={lip:.2f}  resid(iters)={traj}")


if __name__ == "__main__":
    main()
