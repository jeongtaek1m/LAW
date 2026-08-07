"""Shared Agent-Centric BEV World Model, v3 (design Sec. 4, 8, 9, 11).

Fixes carried over from the v1/v2 post-mortems, each tied to a concrete failure:

* **The residual stream is no longer destroyed.** ``world_model_v2._Block`` did
  ``x = self.film(self.n3(x), cond)`` -- an assignment, not a residual add. Since
  FiLM starts as the identity, every block collapsed to ``x <- LayerNorm(x)``,
  wiping the accumulated residual (and its scale) once per layer. Here every
  sub-layer is ``x = x + f(LN(x))``.

* **Cell -> agent routing is made learnable instead of hoped for.** The frozen
  patch teacher encoded content only, so a query token had no idea *where* it
  was, while a neighbour memory token carried its position; cross-attention could
  not answer "is agent j in my cell?". v3 adds the SAME metric positional
  encoding to the query tokens (their cell centre) and to the memory tokens (the
  neighbour's position in the focal frame), so dot-product attention peaks where
  positions agree. Nothing is hard-coded -- it is a learnable prior.

* **No dead branches.** GELU throughout (the v4/v5 flow decoders had a 100% dead
  ReLU); output heads use a small gain rather than exact zero-init, so upstream
  parameters receive gradient from step 0 instead of waiting for the head to
  leave zero.

* **The encoder is learned, not a frozen random projection.** The v1/v2 target
  was a randomly-initialised frozen conv's features, which is neither the
  design's "frozen/EMA BEV encoder" (Sec. 10.1) nor decodable, so its error was
  uninterpretable. v3 predicts explicitly decodable futures -- residual flow and
  occupancy -- against ground-truth rasters.

* **Trajectory validity is an input.** Masks are concatenated to the trajectory
  features so a padded/absent step is distinguishable from "stayed put".
"""

from __future__ import annotations

import math

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _meshgrid_ij(a, b):
    """torch.meshgrid with 'ij' indexing, portable across torch versions.

    torch 1.9 (the mmdet env, where the image backbone lives) has no ``indexing``
    kwarg but already defaults to 'ij'; torch 2.x warns unless it is passed.
    """
    try:
        return torch.meshgrid(a, b, indexing="ij")
    except TypeError:
        return torch.meshgrid(a, b)


__all__ = [
    "metric_pe", "LocalEncoder", "TrajEncoder", "AgentCentricWorldModelV3",
    "FlowDecoder", "OccDecoder", "warp_occupancy", "activation_health",
]


# ---------------------------------------------------------------------------
# positional encoding shared by query tokens and neighbour memory tokens
# ---------------------------------------------------------------------------
def metric_pe(xy: torch.Tensor, dim: int, min_wl: float = 1.0, max_wl: float = 200.0) -> torch.Tensor:
    """Sinusoidal encoding of metric (x, y) with wavelengths spanning BEV scales.

    ``xy``: (..., 2) in metres -> (..., dim). Using *metric* rather than index
    coordinates is what lets a query cell and a neighbour token share a frame.
    """
    assert dim % 4 == 0, "dim must be divisible by 4"
    n = dim // 4
    wl = torch.logspace(0, 1, n, base=max_wl / min_wl, device=xy.device,
                        dtype=torch.float32) * min_wl              # (n,)
    ang = 2 * math.pi * xy[..., None] / wl                        # (...,2,n)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)   # (...,dim)


# ---------------------------------------------------------------------------
# encoder / decoders
# ---------------------------------------------------------------------------
class LocalEncoder(nn.Module):
    """Conv stem over the actor-canonical local BEV -> a spatial token grid.

    (design Sec. 7.4: convolutional downsampling to a small token set; the grid
    layout is kept so tokens stay spatially addressable.)
    """

    def __init__(self, in_channels: int, hidden: int, stride: int = 8, groups: int = 8):
        super().__init__()
        assert stride in (4, 8, 16)
        chans, layers, c_prev = [hidden // 2, hidden, hidden], [], in_channels
        n_down = {4: 2, 8: 3, 16: 4}[stride]
        for i in range(n_down):
            c = chans[min(i, len(chans) - 1)]
            layers += [nn.Conv2d(c_prev, c, 3, stride=2, padding=1),
                       nn.GroupNorm(groups, c), nn.GELU()]
            c_prev = c
        layers += [nn.Conv2d(c_prev, hidden, 3, padding=1)]
        self.net = nn.Sequential(*layers)
        self.stride = stride

    def forward(self, bev: torch.Tensor):
        """(N, C, H, W) -> tokens (N, K, hidden) and their grid shape (h, w)."""
        z = self.net(bev)
        n, c, h, w = z.shape
        return z.flatten(2).transpose(1, 2), (h, w)


class TrajEncoder(nn.Module):
    """E_tau: (x, y, valid) per step -> one vector (design Sec. 8/9.1)."""

    def __init__(self, traj_len: int, hidden: int, scale: float = 20.0):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(nn.Linear(traj_len * 3, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden))

    def forward(self, traj: torch.Tensor, mask: torch.Tensor = None):
        if mask is None:
            mask = torch.ones(*traj.shape[:-1], device=traj.device, dtype=traj.dtype)
        x = torch.cat([traj / self.scale, mask[..., None]], dim=-1)
        return self.net(x.flatten(-2))


class SpaceTimeMemory(nn.Module):
    """Turn each neighbour's plan into a SET of space-time tokens.

    A single pooled vector per neighbour cannot answer the question the decoder
    actually has to answer -- "which actor will be at *this* cell at t+h?" -- so
    the trajectory is emitted as one token per future step, each carrying the
    positional encoding of where that actor will BE at that step (in the focal's
    frame). Query cells carry the encoding of where they ARE, so dot-product
    attention lines a cell up with the actor that will occupy it. This is the
    concrete mechanism whose absence made the earlier neighbour-trajectory effect
    structurally unmeasurable.
    """

    def __init__(self, hidden: int, traj_len: int, relation_dim: int, num_classes: int):
        super().__init__()
        self.hidden = hidden
        self.step_emb = nn.Embedding(traj_len + 1, hidden)     # slot 0 = current pose
        self.valid_emb = nn.Embedding(2, hidden)
        self.rel_proj = nn.Linear(relation_dim, hidden)
        self.class_emb = nn.Embedding(num_classes, hidden)
        self.role_emb = nn.Embedding(2, hidden)
        self.pe_proj = nn.Linear(hidden, hidden)
        self.self_slot = nn.Parameter(torch.zeros(1, 1, 1, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, neighbor_traj, neighbor_traj_mask, neighbor_pos,
                relation_feats, mem_class_ids, mem_role_ids, self_index=None):
        """Build the space-time memory.

        Shapes use ``Af`` focal frames and ``Aj`` conditioning actors -- they are
        equal for the agent-centric model (every actor is its own focal) and
        ``Af = 1`` for the joint-global baseline (one shared ego frame).
        Returns memory ``(B, Af, Aj*(T+1), hidden)``.
        """
        b, af, aj, t, _ = neighbor_traj.shape
        pts = torch.cat([neighbor_pos[:, :, :, None, :], neighbor_traj], dim=3)   # (B,Af,Aj,T+1,2)
        valid = torch.cat([torch.ones_like(neighbor_traj_mask[..., :1]),
                           neighbor_traj_mask], dim=3).long()
        steps = torch.arange(t + 1, device=pts.device)
        tok = (self.pe_proj(metric_pe(pts, self.hidden))
               + self.step_emb(steps)[None, None, None]
               + self.valid_emb(valid)
               + self.rel_proj(relation_feats)[:, :, :, None, :]
               + (self.class_emb(mem_class_ids)
                  + self.role_emb(mem_role_ids))[:, None, :, None, :])
        if self_index is None:
            self_index = torch.arange(af, device=pts.device)[None].expand(b, af)
        is_self = F.one_hot(self_index.clamp_min(0), aj).to(tok.dtype)            # (B,Af,Aj)
        tok = self.norm(tok + is_self[..., None, None] * self.self_slot)
        return tok.reshape(b, af, aj * (t + 1), self.hidden), valid.reshape(b, af, aj * (t + 1))


class _FiLM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.to_gb = nn.Linear(hidden, 2 * hidden)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)

    def forward(self, x, cond):                              # x:(N,K,H) cond:(N,H)
        g, b = self.to_gb(cond).chunk(2, dim=-1)
        return x * g[:, None, :] + b[:, None, :]


class _Block(nn.Module):
    """Pre-LN block; EVERY sub-layer is residual (the v2 bug was a FiLM assignment)."""

    def __init__(self, hidden, heads, dropout=0.0):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(hidden) for _ in range(4))
        self.self_attn = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=dropout)
        self.cross_attn = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=dropout)
        self.film = _FiLM(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(),
                                 nn.Linear(hidden * 2, hidden))

    def forward(self, x, mem, cond, key_padding_mask=None):
        h = self.n1(x)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]
        x = x + self.cross_attn(self.n2(x), mem, mem, key_padding_mask=key_padding_mask,
                                need_weights=False)[0]
        x = x + self.film(self.n3(x), cond)
        x = x + self.ffn(self.n4(x))
        return x


class _ClassAdapter(nn.Module):
    """Lightweight per-class bottleneck adapter (design Sec. 9.3)."""

    def __init__(self, hidden, num_classes, bottleneck=32):
        super().__init__()
        self.down = nn.Embedding(num_classes, hidden * bottleneck)
        self.up = nn.Embedding(num_classes, bottleneck * hidden)
        self.hidden, self.bottleneck = hidden, bottleneck
        nn.init.normal_(self.down.weight, std=hidden ** -0.5)
        nn.init.normal_(self.up.weight, std=1e-3)            # near-identity, but not dead
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, cls):
        n, k, h = x.shape
        wd = self.down(cls).view(n, h, self.bottleneck)
        wu = self.up(cls).view(n, self.bottleneck, h)
        return x + torch.bmm(F.gelu(torch.bmm(self.norm(x), wd)), wu)


class AgentCentricWorldModelV3(nn.Module):
    """W_theta^shared: one transition applied to ego and every surrounding actor."""

    def __init__(self,
                 in_channels: int = 8,
                 hidden: int = 192,
                 n_layers: int = 4,
                 n_heads: int = 6,
                 horizons: Sequence[int] = (2, 4, 8),
                 num_classes: int = 3,
                 traj_len: int = 8,
                 hist_len: int = 2,
                 relation_dim: int = 10,
                 enc_stride: int = 8,
                 use_class_adapter: bool = True,
                 use_neighbor_traj: bool = True,
                 use_self_traj: bool = True,
                 detach_traj_cond: bool = False,
                 head_gain: float = 1e-2):
        super().__init__()
        self.horizons = tuple(horizons)
        self.hidden = hidden
        self.use_class_adapter = use_class_adapter
        self.use_neighbor_traj = use_neighbor_traj
        self.use_self_traj = use_self_traj
        # cf. LAW's fix_detach_wm_waypoint: once tau comes from a motion head, the
        # reconstruction loss would otherwise train it to emit easy-to-predict
        # trajectories. No-op under GT (oracle) conditioning.
        self.detach_traj_cond = detach_traj_cond

        self.encoder = LocalEncoder(in_channels, hidden, stride=enc_stride)
        self.traj_enc = TrajEncoder(traj_len, hidden)
        self.hist_enc = TrajEncoder(hist_len, hidden)
        self.memory = SpaceTimeMemory(hidden, traj_len, relation_dim, num_classes)
        self.class_emb = nn.Embedding(num_classes, hidden)
        self.role_emb = nn.Embedding(2, hidden)               # 0 = surrounding, 1 = ego
        self.pe_proj = nn.Linear(hidden, hidden)
        self.blocks = nn.ModuleList([_Block(hidden, n_heads) for _ in range(n_layers)])
        self.class_adapter = _ClassAdapter(hidden, num_classes)
        self.out_norm = nn.LayerNorm(hidden)
        self.horizon_emb = nn.Embedding(len(self.horizons), hidden)
        self.horizon_heads = nn.ModuleDict({
            str(h): nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            for h in self.horizons})
        for head in self.horizon_heads.values():
            nn.init.normal_(head[-1].weight, std=head_gain)
            nn.init.zeros_(head[-1].bias)

    # -- helpers ------------------------------------------------------------
    def token_centres(self, grid_hw, src_range, device):
        """Metric centres of the encoder's token cells, in the actor frame."""
        h, w = grid_hw
        x0, x1, y0, y1 = src_range
        xs = torch.linspace(x0, x1, w + 1, device=device)[:-1] + (x1 - x0) / (2 * w)
        ys = torch.linspace(y0, y1, h + 1, device=device)[:-1] + (y1 - y0) / (2 * h)
        gy, gx = _meshgrid_ij(ys, xs)
        return torch.stack([gx, gy], -1).reshape(-1, 2)                  # (K,2)

    def forward(self,
                local_bev: torch.Tensor,                 # (B, A, C, H, W) U_{i,t}
                self_traj: torch.Tensor,                 # (B, A, T, 2)
                neighbor_traj: torch.Tensor,             # (B, A, A, T, 2) tau_j^(i)
                neighbor_pos: torch.Tensor,              # (B, A, A, 2) p_j in i's frame
                class_ids: torch.Tensor,                 # (B, A)
                relation_feats: torch.Tensor,            # (B, A, A, rel)
                src_range=None,
                role_ids: Optional[torch.Tensor] = None,
                self_traj_mask: Optional[torch.Tensor] = None,
                neighbor_traj_mask: Optional[torch.Tensor] = None,
                hist_traj: Optional[torch.Tensor] = None,
                hist_mask: Optional[torch.Tensor] = None,
                actor_mask: Optional[torch.Tensor] = None,     # (B, Aj) True = real actor
                interaction_mask: Optional[torch.Tensor] = None,   # (B, Af, Aj)
                mem_class_ids: Optional[torch.Tensor] = None,      # (B, Aj)
                mem_role_ids: Optional[torch.Tensor] = None,       # (B, Aj)
                self_index: Optional[torch.Tensor] = None,         # (B, Af)
                ) -> Dict:
        """Actors of one scene attend to each other; scenes are independent.

        ``Af`` focal frames, ``Aj`` conditioning actors. They coincide for the
        agent-centric model; the joint-global baseline passes ``Af = 1``.
        Returns ``{h: (B*Af, K, hidden)}`` plus ``_grid_hw``.
        """
        b, a = local_bev.shape[:2]
        aj = neighbor_traj.shape[2]
        ba = b * a
        dev = local_bev.device
        mem_class_ids = class_ids if mem_class_ids is None else mem_class_ids
        mem_role_ids = (role_ids if role_ids is not None else torch.zeros_like(class_ids)) \
            if mem_role_ids is None else mem_role_ids
        if self_index is None:
            self_index = torch.arange(a, device=dev)[None].expand(b, a)
        if self.detach_traj_cond:
            self_traj, neighbor_traj = self_traj.detach(), neighbor_traj.detach()
        # design 18.8 trajectory-conditioning ablation. The self plan lives BOTH in
        # the FiLM condition and on the memory diagonal, so an arm that drops it has
        # to drop both -- zeroing only `self_traj` would leave it fully available
        # through the memory and silently make the arm a no-op.
        keep_self = F.one_hot(self_index.clamp_min(0), aj).to(neighbor_traj.dtype)
        if not self.use_self_traj:
            self_traj = torch.zeros_like(self_traj)
            neighbor_traj = neighbor_traj * (1 - keep_self)[..., None, None]
            if neighbor_traj_mask is not None:
                neighbor_traj_mask = neighbor_traj_mask * (1 - keep_self)[..., None]
        if not self.use_neighbor_traj:
            neighbor_traj = neighbor_traj * keep_self[..., None, None]
            if neighbor_traj_mask is not None:
                neighbor_traj_mask = neighbor_traj_mask * keep_self[..., None]

        tokens, grid_hw = self.encoder(local_bev.flatten(0, 1))           # (B*Af,K,H)
        pe_q = self.pe_proj(metric_pe(self.token_centres(grid_hw, src_range, dev), self.hidden))
        x = tokens + pe_q[None]

        cls_emb = self.class_emb(class_ids)                               # (B,Af,H)
        role_ids = role_ids if role_ids is not None else torch.zeros_like(class_ids)
        role = self.role_emb(role_ids)

        if neighbor_traj_mask is None:
            neighbor_traj_mask = torch.ones(*neighbor_traj.shape[:-1], device=dev)
        mem, mem_valid = self.memory(neighbor_traj, neighbor_traj_mask, neighbor_pos,
                                     relation_feats, mem_class_ids, mem_role_ids, self_index)
        n_slot = mem.shape[2] // aj
        mem = mem.reshape(ba, aj * n_slot, self.hidden)

        cond = cls_emb + role
        if self.use_self_traj:
            cond = cond + self.traj_enc(self_traj, self_traj_mask)
        if hist_traj is not None:
            cond = cond + self.hist_enc(hist_traj, hist_mask)
        cond = cond.reshape(ba, self.hidden)

        keep = interaction_mask.bool() if interaction_mask is not None else (
            actor_mask[:, None, :].expand(b, a, aj).bool() if actor_mask is not None else None)
        kpm = None
        if keep is not None:
            kpm = ~keep.repeat_interleave(n_slot, dim=2).reshape(ba, aj * n_slot).clone()
            # a padded focal row would have an all-True mask -> NaN from softmax;
            # let it attend to slot 0 (its output is discarded by the loss mask).
            kpm[kpm.all(dim=1), 0] = False
        for blk in self.blocks:
            x = blk(x, mem, cond, key_padding_mask=kpm)
        if self.use_class_adapter:
            x = self.class_adapter(x, class_ids.reshape(ba))
        x = self.out_norm(x)

        out = {}
        for hi, h in enumerate(self.horizons):
            out[h] = self.horizon_heads[str(h)](x + self.horizon_emb.weight[hi][None, None])
        out["_grid_hw"] = grid_hw
        return out


class _Up(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.GroupNorm(min(groups, cout), cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(min(groups, cout), cout), nn.GELU())

    def forward(self, x):
        return self.net(x)


class _Decoder(nn.Module):
    """Shared upsampling trunk from the token grid back to the source BEV grid."""

    def __init__(self, hidden, out_channels, n_up=3, out_gain=1e-2):
        super().__init__()
        chans = [hidden, max(hidden // 2, 32), max(hidden // 4, 32), max(hidden // 8, 32)]
        self.ups = nn.ModuleList([_Up(chans[i], chans[i + 1]) for i in range(n_up)])
        self.out = nn.Conv2d(chans[n_up], out_channels, 3, padding=1)
        # small (not zero) gain: an exactly-zero last layer starves every upstream
        # parameter of gradient at step 0 and, combined with ReLU, is how the v4/v5
        # decoders ended up with a permanently dead activation.
        nn.init.normal_(self.out.weight, std=out_gain)
        nn.init.zeros_(self.out.bias)

    def forward(self, tokens, grid_hw):
        n, k, c = tokens.shape
        x = tokens.transpose(1, 2).reshape(n, c, *grid_hw)
        for up in self.ups:
            x = up(x)
        return self.out(x)


class FlowDecoder(_Decoder):
    """Per-cell residual displacement (metres) on top of the analytic warp."""

    def __init__(self, hidden, max_res: float = 30.0, **kw):
        super().__init__(hidden, 2, **kw)
        self.max_res = max_res

    def forward(self, tokens, grid_hw):
        return torch.tanh(super().forward(tokens, grid_hw)) * self.max_res


class OccDecoder(_Decoder):
    """Direct future-occupancy logits (dense auxiliary signal, design 18.10)."""

    def __init__(self, hidden, **kw):
        super().__init__(hidden, 1, **kw)


# ---------------------------------------------------------------------------
# warping utilities
# ---------------------------------------------------------------------------
def _normalize(pts, rng):
    x0, x1, y0, y1 = rng
    return torch.stack([2 * (pts[..., 0] - x0) / (x1 - x0) - 1,
                        2 * (pts[..., 1] - y0) / (y1 - y0) - 1], dim=-1)


def analytic_source(W: torch.Tensor, tgt_centres: torch.Tensor) -> torch.Tensor:
    """Where each target-frame cell's content sits in the CURRENT frame if the
    world is static: ``q = W p'``. Returns (N, Ht, Wt, 2)."""
    ht, wt, _ = tgt_centres.shape
    p = torch.cat([tgt_centres, torch.ones_like(tgt_centres[..., :1])], -1).reshape(-1, 3)
    q = torch.einsum("nij,kj->nki", W.to(tgt_centres.dtype), p)[..., :2]
    return q.reshape(-1, ht, wt, 2)


def sample_field(field: torch.Tensor, at_xy: torch.Tensor, src_range) -> torch.Tensor:
    """Evaluate a (N, C, Hs, Ws) field defined on the source grid at (N, Ht, Wt, 2) metric points.

    The world model reasons in the actor's frame at ``t`` -- its tokens, the
    neighbour positions and the trajectories all live there -- but the prediction
    is indexed by cells of the actor's frame at ``t+h``. Evaluating the decoded
    field at the analytic source ``W p'`` is what makes the two agree; indexing a
    current-frame decoder output directly by future-frame cells (as the v4/v5
    scripts did) misaligns them by the actor's own displacement, which at h = 4 s
    is tens of metres.
    """
    grid = _normalize(at_xy, src_range).to(field.dtype)
    return F.grid_sample(field, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def warp_occupancy(occ_src: torch.Tensor,
                   W: torch.Tensor,
                   tgt_centres: torch.Tensor,
                   src_range,
                   residual: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Sample the current occupancy at each future cell's source location.

    ``occ_src``: (N, Hs, Ws) occupancy in the actor frame at ``t``.
    ``W``: (N, 3, 3) SE(2) mapping future-frame coords -> current-frame coords.
    ``tgt_centres``: (Ht, Wt, 2) metric centres of the target grid.
    ``residual``: optional (N, 2, Ht, Wt) displacement in CURRENT-frame metres,
    subtracted from the analytic source (so ``residual == 0`` reproduces the
    analytic warp exactly -- the model's zero is the baseline).
    """
    src = analytic_source(W, tgt_centres.to(occ_src.dtype))
    if residual is not None:
        src = src - residual.permute(0, 2, 3, 1)
    grid = _normalize(src, src_range).to(occ_src.dtype)
    return F.grid_sample(occ_src[:, None], grid, mode="bilinear",
                         padding_mode="zeros", align_corners=True)[:, 0]


@torch.no_grad()
def activation_health(module: nn.Module, sample_input) -> Dict[str, float]:
    """Fraction of positive pre-activations per nonlinearity -- catches dead branches.

    STATUS.md's post-mortem ("the flow decoder's 2nd ReLU is 100% dead") is exactly
    what this reports, live, instead of after a wasted run.
    """
    stats, handles = {}, []

    def hook(name):
        def fn(mod, inp, out):
            x = inp[0]
            stats[name] = float((x > 0).float().mean())
        return fn

    for name, m in module.named_modules():
        if isinstance(m, (nn.ReLU, nn.GELU, nn.LeakyReLU)):
            handles.append(m.register_forward_hook(hook(name)))
    try:
        module(*sample_input) if isinstance(sample_input, (list, tuple)) else module(sample_input)
    finally:
        for h in handles:
            h.remove()
    return stats
