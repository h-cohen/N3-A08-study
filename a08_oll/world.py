"""Stage 1 world simulator (spec 5.1).

Single-domain square [-1, 1]^2 with clipping at the walls and a patch P.
All randomness goes through an explicit ``torch.Generator`` passed by the caller.
"""
import torch

# Domain bounds (per dimension).
LO = -1.0
HI = 1.0

# Patch P = {x in [-1, 0], y in [0, 1]}.
P_XMIN, P_XMAX = -1.0, 0.0
P_YMIN, P_YMAX = 0.0, 1.0


def flow(s, world="default", amp=0.06):
    """Deterministic drift field f(s) at pre-transition state s (shape (..., 2))."""
    s = torch.as_tensor(s, dtype=torch.float32)
    if world == "default":
        return amp * torch.stack([torch.sin(3.0 * s[..., 1]), torch.cos(3.0 * s[..., 0])], dim=-1)
    if world == "symmetric":
        return amp * torch.stack([torch.sin(3.0 * s[..., 0]), torch.cos(3.0 * s[..., 1])], dim=-1)
    raise ValueError(f"unknown world {world!r}")


def in_patch(s):
    """Boolean mask of states inside the patch P."""
    s = torch.as_tensor(s, dtype=torch.float32)
    return (
        (s[..., 0] >= P_XMIN) & (s[..., 0] <= P_XMAX)
        & (s[..., 1] >= P_YMIN) & (s[..., 1] <= P_YMAX)
    )


def dist_in(s):
    """Signed distance to the patch P: positive inside, negative outside."""
    s = torch.as_tensor(s, dtype=torch.float32)
    x, y = s[..., 0], s[..., 1]
    inside = in_patch(s)
    # distance outside (axis-aligned rectangle)
    dx = torch.clamp(P_XMIN - x, min=0.0) + torch.clamp(x - P_XMAX, min=0.0)
    dy = torch.clamp(P_YMIN - y, min=0.0) + torch.clamp(y - P_YMAX, min=0.0)
    d_out = torch.sqrt(dx ** 2 + dy ** 2)
    # distance inside (to nearest boundary)
    d_in = torch.min(
        torch.stack([x - P_XMIN, P_XMAX - x, y - P_YMIN, P_YMAX - y], dim=-1), dim=-1
    ).values
    return torch.where(inside, d_in, -d_out)


def dist_to_patch(s):
    """Unsigned distance to the patch (0 inside)."""
    return torch.clamp(-dist_in(s), min=0.0)


def in_U_far(s, u_far_dist=0.15):
    """Points of the complement U of P at distance > u_far_dist from P."""
    return (~in_patch(s)) & (dist_to_patch(s) > u_far_dist)


def dynamics_rot(s, d):
    """Per-state 2x2 dynamics rotation R_d(s) (shape (..., 2, 2))."""
    s = torch.as_tensor(s, dtype=torch.float32)
    shp = s.shape[:-1]
    eye = torch.eye(2, dtype=s.dtype, device=s.device)
    if d in ("base", "patch_current"):
        return eye.expand(*shp, 2, 2).clone()
    if d == "global_gain":
        return (0.6 * eye).expand(*shp, 2, 2).clone()
    if d == "xflip_action":
        R = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=s.dtype, device=s.device)
        return R.expand(*shp, 2, 2).clone()
    if d == "patch_reverse":
        R = -eye
        mask = in_patch(s)
    elif d == "patch_friction":
        R = 0.4 * eye
        mask = in_patch(s)
    else:
        raise ValueError(f"unknown dynamics context {d!r}")
    return torch.where(mask[..., None, None], R.expand(*shp, 2, 2), eye.expand(*shp, 2, 2))


def step(s, a, d, generator=None, sigma_s=0.005, world="default", g=0.12, amp=0.06,
         patch_push=0.10):
    """One transition: s' = clip(s + g R_d(s) a_c + f(s) + eps, -1, 1).

    ``generator`` is required when ``sigma_s > 0`` (deterministic otherwise).

    ``patch_current`` (V6/C12): inside P, after the normal step, add
    ``patch_push`` to x (then clip).
    """
    s = torch.as_tensor(s, dtype=torch.float32)
    a = torch.as_tensor(a, dtype=torch.float32)
    a_c = torch.clamp(a, -1.0, 1.0)
    R = dynamics_rot(s, d)
    Ra = torch.einsum("...ij,...j->...i", R, a_c)
    s_next = s + g * Ra + flow(s, world, amp)
    if d == "patch_current":
        push = torch.zeros_like(s_next)
        push[..., 0] = patch_push
        s_next = s_next + torch.where(in_patch(s)[..., None], push, torch.zeros_like(s_next))
    if sigma_s > 0:
        if generator is None:
            raise ValueError("a generator is required when sigma_s > 0")
        eps = torch.randn(s.shape, generator=generator, dtype=s.dtype) * sigma_s
        s_next = s_next + eps
    return torch.clamp(s_next, LO, HI)


def sample_states(n, generator, lo=(-1.0, -1.0), hi=(1.0, 1.0)):
    """Uniform states over a box (default: the whole domain)."""
    xs = torch.rand(n, generator=generator) * (hi[0] - lo[0]) + lo[0]
    ys = torch.rand(n, generator=generator) * (hi[1] - lo[1]) + lo[1]
    return torch.stack([xs, ys], dim=1)


def sample_patch(n, generator):
    """Uniform states inside P."""
    return sample_states(n, generator, lo=(P_XMIN, P_YMIN), hi=(P_XMAX, P_YMAX))


def sample_actions(n, generator):
    """Uniform actions on [-1, 1]^2."""
    return torch.rand(n, 2, generator=generator) * 2.0 - 1.0
