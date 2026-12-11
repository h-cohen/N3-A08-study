"""T7: C10 equivalence (spec 5.1 / section 7)."""
import torch

from a08_oll import world


def test_c10_equivalence(renderer, enc):
    g = torch.Generator().manual_seed(12345)
    n = 10000
    s = world.sample_states(n, g)
    a = world.sample_actions(n, g)

    # C10a: next state under base dynamics (symmetric world), mirror rendering.
    s_a = world.step(s, a, "base", generator=None, sigma_s=0.0, world="symmetric")
    z_a = enc(renderer(s_a, "mirror"))

    # C10b: next state under xflip_action from state M s, base rendering.
    Ms = s @ renderer.M.T
    s_b = world.step(Ms, a, "xflip_action", generator=None, sigma_s=0.0, world="symmetric")
    z_b = enc(renderer(s_b, "base"))

    max_diff = (z_a - z_b).abs().max().item()
    print(f"T7 max |z_a - z_b| = {max_diff:.3e} (criterion <= 1e-6)")
    assert max_diff <= 1e-6
