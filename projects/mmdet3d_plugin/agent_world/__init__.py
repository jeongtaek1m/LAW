"""Shared Agent-Centric BEV World Model components.

Implements the design in ``shared_agent_centric_bev_world_model_design.md`` on
top of the LAW/VAD codebase, built incrementally per the Section 23 priority
order. Currently provides Priority-1 coordinate geometry (see :mod:`.geometry`).
"""

from .geometry import (
    rot2d,
    se2_matrix,
    invert_se2,
    ego_to_agent_matrix,
    transform_points,
    transform_trajectory,
    metric_to_norm_matrix,
    local_grid_to_metric_matrix,
    build_local_affine_theta,
    crop_warp_local_bev,
    metric_to_bev_pix,
    bev_pix_to_metric,
    pairwise_relation_features,
)

__all__ = [
    "rot2d",
    "se2_matrix",
    "invert_se2",
    "ego_to_agent_matrix",
    "transform_points",
    "transform_trajectory",
    "metric_to_norm_matrix",
    "local_grid_to_metric_matrix",
    "build_local_affine_theta",
    "crop_warp_local_bev",
    "metric_to_bev_pix",
    "bev_pix_to_metric",
    "pairwise_relation_features",
]
