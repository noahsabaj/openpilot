"""Unified 20 Hz E2E urban planner: Dual RGB + Upper-FOV + DeepSets 360° BEV + Route + Scarab bridge."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConvBlock(nn.Module):
  def __init__(self, c_in: int, c_out: int, stride: int = 2):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
      nn.BatchNorm2d(c_in),
      nn.GELU(),
      nn.Conv2d(c_in, c_out, 1, bias=False),
      nn.BatchNorm2d(c_out),
      nn.GELU(),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)


class TinyE2EVision(nn.Module):
  """Compact depthwise-separable RGB encoder with avg+max pooling (preserves tiny overhead signal bulbs)."""

  def __init__(self, in_ch: int = 3, channels: tuple[int, ...] = (24, 36, 48, 64), emb_dim: int = 64):
    super().__init__()
    c0 = channels[0]
    self.stem = nn.Sequential(
      nn.Conv2d(in_ch, c0, 3, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(c0),
      nn.GELU(),
    )
    blocks = []
    prev = c0
    for c in channels[1:]:
      blocks.append(DSConvBlock(prev, c, stride=2))
      prev = c
    self.blocks = nn.Sequential(*blocks)
    self.proj = nn.Sequential(nn.Linear(prev * 2, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.blocks(self.stem(x))
    pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
    return self.proj(pooled)


class DeepSetsBEVEncoder(nn.Module):
  """Permutation-invariant 360° BEV track encoder (masked mean + masked max)."""

  def __init__(self, token_dim: int = 9, hidden_dim: int = 64, emb_dim: int = 64):
    super().__init__()
    self.phi = nn.Sequential(
      nn.Linear(token_dim, 48),
      nn.LayerNorm(48),
      nn.GELU(),
      nn.Linear(48, hidden_dim),
      nn.LayerNorm(hidden_dim),
      nn.GELU(),
    )
    self.proj = nn.Sequential(
      nn.Linear(hidden_dim * 2, emb_dim),
      nn.LayerNorm(emb_dim),
      nn.GELU(),
    )

  def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # tokens: (B, K, 9), mask: (B, K) bool
    h = self.phi(tokens)
    m = mask.unsqueeze(-1).to(h.dtype)  # (B, K, 1)
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_pool = (h * m).sum(dim=1) / denom
    # Masked max: avoid -inf when a sample has 0 tracks.
    neg_big = torch.full_like(h, -1e4)
    h_masked = torch.where(mask.unsqueeze(-1), h, neg_big)
    has_any = mask.any(dim=1, keepdim=True)
    max_pool = torch.where(has_any, h_masked.amax(dim=1), torch.zeros_like(mean_pool))
    return self.proj(torch.cat([mean_pool, max_pool], dim=1))


class E2EUrbanPlanner(nn.Module):
  """Multi-task 20 Hz planner trained offline on real AV2 and closed-loop via MetaDrive DAgger."""

  def __init__(self, bev_dim: int = 9, route_dim: int = 24, scarab_dim: int = 512):
    super().__init__()
    self.vis_narrow = TinyE2EVision(in_ch=3, channels=(32, 48, 64, 96), emb_dim=64)
    # Upper-FOV uses 3 stride-2 stages (48x128 -> 6x16) so 4-6 px traffic lights stay crisp before max-pool.
    self.vis_upper = TinyE2EVision(in_ch=3, channels=(24, 36, 48), emb_dim=48)
    self.bev_enc = DeepSetsBEVEncoder(token_dim=bev_dim, hidden_dim=64, emb_dim=64)
    self.route_enc = nn.Sequential(
      nn.Linear(route_dim, 64),
      nn.LayerNorm(64),
      nn.GELU(),
      nn.Linear(64, 64),
      nn.LayerNorm(64),
      nn.GELU(),
    )
    self.scarab_bridge = nn.Sequential(
      nn.Dropout(0.30),
      nn.Linear(scarab_dim, 64),
      nn.LayerNorm(64),
      nn.GELU(),
    )

    fused_dim = 64 + 48 + 64 + 64 + 64  # 304
    self.trunk = nn.Sequential(
      nn.Linear(fused_dim, 256),
      nn.LayerNorm(256),
      nn.GELU(),
      nn.Dropout(0.15),
      nn.Linear(256, 192),
      nn.LayerNorm(192),
      nn.GELU(),
      nn.Linear(192, 128),
      nn.LayerNorm(128),
      nn.GELU(),
    )

    self.control_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2))
    self.plan_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 10))
    self.aux_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 6))
    self.decel_head = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))

  def forward(
    self,
    img_narrow: torch.Tensor,
    img_upper: torch.Tensor,
    route_vec: torch.Tensor,
    *,
    bev_tokens: torch.Tensor | None = None,
    bev_mask: torch.Tensor | None = None,
    has_bev: torch.Tensor | None = None,
    scarab_hidden: torch.Tensor | None = None,
    has_scarab: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    bsz = img_narrow.shape[0]
    dev = img_narrow.device
    dtype = img_narrow.dtype

    e_n = self.vis_narrow(img_narrow)
    e_u = self.vis_upper(img_upper)
    e_r = self.route_enc(route_vec)

    if bev_tokens is not None and bev_mask is not None:
      e_b = self.bev_enc(bev_tokens, bev_mask)
      if has_bev is not None:
        e_b = e_b * has_bev.view(bsz, 1).to(dtype)
    else:
      e_b = torch.zeros((bsz, 64), device=dev, dtype=dtype)

    if scarab_hidden is not None:
      e_s = self.scarab_bridge(scarab_hidden)
      if has_scarab is not None:
        e_s = e_s * has_scarab.view(bsz, 1).to(dtype)
    else:
      e_s = torch.zeros((bsz, 64), device=dev, dtype=dtype)

    z = self.trunk(torch.cat([e_n, e_u, e_b, e_r, e_s], dim=1))
    ctrl_raw = self.control_head(z)
    curv_left = 0.25 * torch.tanh(ctrl_raw[:, 0])
    # Map smoothly into [-3.5, +2.0] m/s^2 (midpoint -0.75, half-span 2.75).
    accel_mps2 = 2.75 * torch.tanh(ctrl_raw[:, 1]) - 0.75
    plan_xy = self.plan_head(z).view(bsz, 5, 2)
    aux = self.aux_head(z)
    decel_mps2 = F.softplus(self.decel_head(z).squeeze(-1))

    return {
      'curv_left': curv_left,
      'accel_mps2': accel_mps2,
      'plan_xy': plan_xy,
      'stop_logit': aux[:, 0],
      'signal_logits': aux[:, 1:5],  # none, red, yellow, green
      'yield_logit': aux[:, 5],
      'decel_mps2': decel_mps2,
    }


def count_params(model: nn.Module) -> int:
  return int(sum(p.numel() for p in model.parameters()))


def benchmark_latency(model: nn.Module, *, n_warmup: int = 10, n_iters: int = 60) -> dict[str, float]:
  """Measure batch=1 single-frame 20 Hz latency on CPU and Apple Silicon MPS (if available)."""
  res: dict[str, float] = {}
  orig_dev = next(model.parameters()).device
  was_train = model.training

  def _bench(dev_str: str) -> float:
    dev = torch.device(dev_str)
    m = model.to(dev).eval()
    img_n = torch.randn(1, 3, 64, 128, device=dev)
    img_u = torch.randn(1, 3, 48, 128, device=dev)
    route = torch.randn(1, 24, device=dev)
    bev = torch.randn(1, 12, 9, device=dev)
    mask = torch.ones(1, 12, dtype=torch.bool, device=dev)
    hb = torch.ones(1, device=dev)
    sc = torch.randn(1, 512, device=dev)
    hs = torch.ones(1, device=dev)
    with torch.no_grad():
      for _ in range(n_warmup):
        m(img_n, img_u, route, bev_tokens=bev, bev_mask=mask, has_bev=hb, scarab_hidden=sc, has_scarab=hs)
      if dev_str == 'mps':
        torch.mps.synchronize()
      t0 = time.perf_counter()
      for _ in range(n_iters):
        m(img_n, img_u, route, bev_tokens=bev, bev_mask=mask, has_bev=hb, scarab_hidden=sc, has_scarab=hs)
      if dev_str == 'mps':
        torch.mps.synchronize()
      return (time.perf_counter() - t0) * 1000.0 / n_iters

  res['cpu_ms'] = round(_bench('cpu'), 2)
  if torch.backends.mps.is_available():
    res['mps_ms'] = round(_bench('mps'), 2)
  model.to(orig_dev)
  if was_train:
    model.train()
  return res
