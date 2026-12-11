"""Random-shooting planner (spec 5.10).

NC = 64 candidate action sequences of horizon H = 8, actions uniform on
[-1, 1]^2, generated from a per-episode generator.  The rollout is in canonical
space under the model in use; the best sequence is executed open-loop in the
true current world.  The oracle candidate d* is the best of the same 64
candidates rolled out under the true (deterministic) dynamics.
"""
import torch


class Planner:
    def __init__(self, NC=64, H=8):
        self.NC = NC
        self.H = H

    def candidates(self, generator):
        return torch.rand(self.NC, self.H, 2, generator=generator) * 2.0 - 1.0

    def plan(self, lens, ledger, z0, z_goal, cand):
        """Best candidate under the model (canonical-space rollout)."""
        u0 = lens(z0)
        ug = lens(z_goal)
        u = u0.expand(self.NC, -1).clone()
        for t in range(self.H):
            u = u + ledger.predict(u, cand[:, t, :])
        score = ((u - ug) ** 2).sum(-1)
        return cand[score.argmin()]

    def plan_dstar(self, cand, s0, s_goal, step_batch):
        """Best final true distance among the candidates (deterministic dynamics).

        ``step_batch(s, a)`` steps a batch of states under the true dynamics with
        zero process noise.
        """
        s = s0.expand(self.NC, -1).clone()
        for t in range(self.H):
            s = step_batch(s, cand[:, t, :])
        d = (s - s_goal).norm(dim=-1)
        return float(d.min())
