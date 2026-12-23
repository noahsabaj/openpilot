"""The driving network with one recurrent layer, and two versions with that layer's state erased every tick.

`recall` is erased too, but its list of tracked people also holds those who went out of sight (`recall.py`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.route import ROAD_DIM

from e2e_planner.model import E2EUrbanPlanner
from e2e_planner.train_dagger import E2ENeuralPolicy

from .recall import Recall

UNITS = 128
ARMS = ("memory", "erased", "recall")


class MemoryPlanner(nn.Module):
    """`E2EUrbanPlanner` with a GRU after its trunk. The added path starts at exactly zero."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm = arm
        self.base = E2EUrbanPlanner(bev_dim=ROAD_DIM)
        self.gru = nn.GRU(UNITS, UNITS)
        self.back = nn.Linear(UNITS, UNITS)
        nn.init.zeros_(self.back.weight)
        nn.init.zeros_(self.back.bias)

    def frames(self, near, upper, route, tokens, mask, has_bev):
        """Trunk features for independent frames, as in `E2EUrbanPlanner.forward` without recorded-model features."""
        b = self.base
        seen = b.bev_enc(tokens, mask) * has_bev[:, None]
        missing = torch.zeros(len(near), 64, device=near.device, dtype=near.dtype)
        return b.trunk(torch.cat([b.vis_narrow(near), b.vis_upper(upper), seen, b.route_enc(route), missing], dim=1))

    def heads(self, z):
        b = self.base
        control, aux = b.control_head(z), b.aux_head(z)
        return dict(
            curv_left=0.25 * torch.tanh(control[..., 0]),
            accel_mps2=2.75 * torch.tanh(control[..., 1]) - 0.75,
            stop_logit=aux[..., 0],
            signal_logits=aux[..., 1:5],
            yield_logit=aux[..., 5],
            decel_mps2=F.softplus(b.decel_head(z).squeeze(-1)),
        )

    def recur(self, z, state):
        """z is (time, batch, units). Returns the features to use and the state to carry."""
        steps, batch, units = z.shape
        if state is None:
            state = z.new_zeros(1, batch, units)
        if self.arm != "memory":
            flat = z.reshape(1, steps * batch, units)
            out, _ = self.gru(flat, z.new_zeros(1, steps * batch, units))
            return z + self.back(out.view(steps, batch, units)), torch.zeros_like(state)
        out, state = self.gru(z, state)
        return z + self.back(out), state


class Driver(nn.Module):
    """One tick at a time, with the call signature the closed-loop policy expects."""

    def __init__(self, planner):
        super().__init__()
        self.planner = planner
        self.reset()

    def reset(self):
        self.state = None
        self.recall = Recall() if self.planner.arm == "recall" else None

    def forward(self, near, upper, route, *, bev_tokens, bev_mask, has_bev, scarab_hidden=None, has_scarab=None):
        if self.recall is not None:
            found = self.recall.step(bev_tokens[0].cpu().numpy(), bev_mask[0].cpu().numpy(), route[0].cpu().numpy())
            bev_tokens, bev_mask = (torch.from_numpy(a)[None].to(route.device) for a in found)
        z = self.planner.frames(near, upper, route, bev_tokens, bev_mask, has_bev)
        z, self.state = self.planner.recur(z[None], self.state)
        return self.planner.heads(z[0])


class MemoryPolicy(E2ENeuralPolicy):
    def __init__(self, planner, name, route_spacing=None):
        super().__init__(Driver(planner), name=name, route_spacing=route_spacing)

    def reset(self, spec):
        super().reset(spec)
        self.model.reset()


def fresh(arm, parent):
    """A new arm that drives exactly like the parent checkpoint."""
    planner = MemoryPlanner(arm)
    planner.base.load_state_dict(torch.load(parent, weights_only=True, map_location="cpu")["state_dict"])
    return planner


def save(path, planner, **record):
    torch.save(dict(arm=planner.arm, simulator=VERSION, state_dict={k: v.detach().cpu().clone() for k, v in planner.state_dict().items()}, **record), path)


def load(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    planner = MemoryPlanner(saved["arm"])
    planner.load_state_dict(saved["state_dict"])
    return planner.eval()


def is_memory_checkpoint(path):
    return "arm" in torch.load(path, weights_only=True, map_location="cpu")


def policy(path):
    """Load either kind of checkpoint as a closed-loop policy."""
    from .train import load_policy, route_spacing

    if not is_memory_checkpoint(path):
        return load_policy(path)
    return MemoryPolicy(load(path), path.stem, route_spacing(torch.load(path, weights_only=True, map_location="cpu")))
