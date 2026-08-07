"""Images -> BEV, by geometry. The missing link for a true image-input pipeline.

Everything in `agent_world` so far consumed a BEV that was either ground-truth
rasters or a frozen backbone's cache. This module closes the gap: it takes a
multi-camera feature pyramid and lifts it into a metric BEV grid in the LIDAR
frame, differentiably, so gradients reach the image backbone.

Why a plain projection lift rather than BEVFormer's deformable attention: the
released VAD checkpoint scores detection mAP 0.000 in this environment (verified
through the upstream repo's own evaluator, with GT-as-prediction scoring 0.946 as
a positive control), and the cause was not found. Rebuilding the lift out of
components that can be checked one at a time -- and are checked, in
`tests/test_bev_lift.py` -- avoids inheriting whatever is wrong there. There are
no learned sampling offsets: every BEV cell samples exactly where the calibration
says it should, so the geometry is falsifiable rather than hopeful.

Mechanism, per BEV cell:
  1. take ``n_z`` points along a vertical pillar at that cell's metric centre;
  2. project each with ``lidar2img`` into all cameras;
  3. bilinearly sample the feature map wherever the projection lands in front of
     the camera and inside the image;
  4. average over the valid (camera, height) samples -- cells no camera sees are
     zero, and their mask is returned so downstream code can tell "empty" from
     "unobserved".
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["GeometricBEVLift"]


def _meshgrid_ij(a, b):
    try:
        return torch.meshgrid(a, b, indexing="ij")
    except TypeError:
        return torch.meshgrid(a, b)


class GeometricBEVLift(nn.Module):
    """(B, N, C, H, W) camera features + lidar2img -> (B, C_out, Hb, Wb) BEV.

    ``pc_range`` is (x0, y0, z0, x1, y1, z1) in the LIDAR frame. Note nuScenes
    mounts LIDAR_TOP rotated ~-90 deg, so +y is FORWARD; the grid follows the
    agent_world convention that rows index y and columns index x.
    """

    def __init__(self, in_channels=256, out_channels=256, pc_range=(-15., -30., -2., 15., 30., 2.),
                 bev_hw=(100, 100), n_z=4, n_levels=1):
        super().__init__()
        self.pc_range = tuple(float(v) for v in pc_range)
        self.bev_hw = tuple(int(v) for v in bev_hw)
        self.n_z = int(n_z)
        self.n_levels = int(n_levels)
        # per-height weighting: the ground plane and the car-roof plane carry very
        # different evidence, and a flat mean would blur them together
        self.z_weight = nn.Parameter(torch.zeros(self.n_z))
        self.level_weight = nn.Parameter(torch.zeros(self.n_levels))
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels),
            nn.GELU(), nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.register_buffer("_pillar", self._make_pillar(), persistent=False)

    def _make_pillar(self):
        x0, y0, z0, x1, y1, z1 = self.pc_range
        Hb, Wb = self.bev_hw
        xs = torch.linspace(x0, x1, Wb)
        ys = torch.linspace(y0, y1, Hb)
        gy, gx = _meshgrid_ij(ys, xs)                                  # (Hb, Wb)
        zs = torch.linspace(z0, z1, self.n_z)
        pts = torch.stack([gx[None].expand(self.n_z, -1, -1),
                           gy[None].expand(self.n_z, -1, -1),
                           zs[:, None, None].expand(-1, Hb, Wb),
                           torch.ones(self.n_z, Hb, Wb)], dim=-1)      # (nz,Hb,Wb,4)
        return pts.reshape(-1, 4)                                      # (nz*Hb*Wb, 4)

    def forward(self, feats, lidar2img, img_shape):
        """``feats``: list of (B, N, C, h, w) per FPN level (or one tensor).
        ``lidar2img``: (B, N, 4, 4) mapping LIDAR homogeneous coords to pixels of
        the ORIGINAL (pre-resize) image. ``img_shape``: (H_img, W_img) of the
        images actually fed to the backbone, used to normalise pixel coords."""
        if torch.is_tensor(feats):
            feats = [feats]
        B, N = feats[0].shape[:2]
        Hb, Wb = self.bev_hw
        P = self._pillar.to(feats[0].dtype).to(feats[0].device)        # (K,4)
        K = P.shape[0]
        H_img, W_img = img_shape

        # LIDAR pillar points -> pixels, per camera
        uvw = torch.einsum("bnij,kj->bnki", lidar2img.to(P.dtype), P)  # (B,N,K,4)
        z = uvw[..., 2]
        eps = 1e-5
        u = uvw[..., 0] / z.clamp_min(eps)
        v = uvw[..., 1] / z.clamp_min(eps)
        valid = (z > eps) & (u >= 0) & (u < W_img) & (v >= 0) & (v < H_img)
        # grid_sample wants [-1, 1]
        gu = (u / max(W_img - 1, 1)) * 2 - 1
        gv = (v / max(H_img - 1, 1)) * 2 - 1
        grid = torch.stack([gu, gv], dim=-1).clamp(-2, 2)              # (B,N,K,2)

        lw = torch.softmax(self.level_weight, 0)
        acc = 0.0
        for li, f in enumerate(feats[: self.n_levels]):
            C = f.shape[2]
            s = F.grid_sample(f.reshape(B * N, C, *f.shape[-2:]),
                              grid.reshape(B * N, K, 1, 2),
                              mode="bilinear", padding_mode="zeros",
                              align_corners=True)                      # (B*N,C,K,1)
            acc = acc + lw[li] * s.reshape(B, N, C, K)
        w = valid.to(acc.dtype)                                        # (B,N,K)
        num = (acc * w[:, :, None]).sum(1)                             # (B,C,K)
        den = w.sum(1).clamp_min(1.0)[:, None]                         # (B,1,K)
        bev = (num / den).reshape(B, -1, self.n_z, Hb, Wb)

        zw = torch.softmax(self.z_weight, 0)[None, None, :, None, None]
        bev = (bev * zw).sum(2)                                        # (B,C,Hb,Wb)
        seen = valid.any(1).reshape(B, self.n_z, Hb, Wb).any(1)        # (B,Hb,Wb)
        return self.proj(bev), seen
