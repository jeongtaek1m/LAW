"""Controlled synthetic validation of the Agent-Centric World Model module.

Tests the module's core capability and the design's Minimum Success Criteria 1 & 2
(Section 29) in a clean *action-conditioned* world where the future latent is a
deterministic function of each actor's trajectory:

    U*_{t+h} = U_t + f(tau)          (f = fixed random linear map, unknown to the model)

  1. World-prediction validity:        Error_model   < Error_static-copy   (learns f)
  2. Trajectory-conditioning validity: Error_correct < Error_shuffled      (uses tau)

This isolates the transition module (interaction + class adapter + residual
multi-horizon heads) from the BEV encoder, exercising the full forward path and
the static-copy / trajectory-shuffle diagnostics. CPU-only, ~10s.

    python projects/mmdet3d_plugin/agent_world/tests/test_world_model_synthetic.py
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import os
import sys

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from agent_world.world_model import (  # noqa: E402
    AgentCentricWorldModel, awm_loss,
)
from agent_world.geometry import pairwise_relation_features  # noqa: E402

torch.manual_seed(0)

NTOK, HID, T, HORIZON = 8, 64, 6, 6
C, H, W = 2, 8, 8            # dummy BEV shape (tokens are passed explicitly)

# fixed, unknown-to-the-model action->latent-delta map  f(tau)
_G = torch.Generator().manual_seed(123)
W_MAP = torch.randn(T * 2, NTOK * HID, generator=_G) * 0.6


def make_scene(n, seed):
    g = torch.Generator().manual_seed(seed)
    vx = (torch.rand(n, generator=g) - 0.5) * 12.0
    vel = torch.stack([vx, (torch.rand(n, generator=g) - 0.5) * 4.0], dim=-1)
    steps = torch.arange(1, T + 1).float()
    traj = vel[:, None, :] * steps[None, :, None]                     # (n,T,2) cumulative
    tok_t = torch.randn(n, NTOK, HID, generator=g)                    # current latent
    traj_flat = traj.reshape(n, -1) / 12.0                            # scale-normalized
    delta = (traj_flat @ W_MAP).reshape(n, NTOK, HID)                 # f(tau)
    target = tok_t + delta

    class_ids = torch.randint(0, 3, (n,), generator=g)
    states = torch.zeros(n, 5)
    states[:, 3], states[:, 4] = vel[:, 0] * 0.1, vel[:, 1] * 0.1
    rel = pairwise_relation_features(states, classes=class_ids).float()
    dummy_bev = torch.zeros(n, C, H, W)
    return dummy_bev, tok_t, target, traj, class_ids, rel


def test_world_model_beats_static_and_uses_trajectory():
    n = 8
    wm = AgentCentricWorldModel(
        in_channels=C, hidden=HID, n_tokens=NTOK, n_interaction_layers=2,
        n_heads=4, horizons=(HORIZON,), num_classes=3, traj_len=T, relation_dim=10)
    opt = torch.optim.Adam(wm.parameters(), lr=3e-3)

    train = [make_scene(n, seed=s) for s in range(1, 33)]
    val = [make_scene(n, seed=s) for s in range(100, 108)]

    wm.train()
    for step in range(1200):
        bev, tok_t, target, traj, cls, rel = train[step % len(train)]
        pred = wm(bev, traj, cls, rel, tokens=tok_t)[HORIZON]
        loss = awm_loss(pred, target)
        opt.zero_grad(); loss.backward(); opt.step()

    wm.eval()
    model_err = static_err = shuf_err = 0.0
    with torch.no_grad():
        for bev, tok_t, target, traj, cls, rel in val:
            model_err += awm_loss(wm(bev, traj, cls, rel, tokens=tok_t)[HORIZON], target).item()
            static_err += awm_loss(tok_t, target).item()                       # copy current
            perm = torch.randperm(traj.shape[0])
            shuf_err += awm_loss(wm(bev, traj[perm], cls, rel, tokens=tok_t)[HORIZON], target).item()
    k = len(val)
    model_err, static_err, shuf_err = model_err / k, static_err / k, shuf_err / k

    print(f"  model={model_err:.4f}  static-copy={static_err:.4f}  shuffled-traj={shuf_err:.4f}")
    assert static_err > 0.02, f"sanity: static-copy should be clearly nonzero, got {static_err:.4f}"
    assert model_err < 0.9 * static_err, \
        f"criterion 1 FAILED: model {model_err:.4f} !< 0.9*static {static_err:.4f}"
    assert model_err < 0.9 * shuf_err, \
        f"criterion 2 FAILED: correct {model_err:.4f} !< 0.9*shuffled {shuf_err:.4f}"
    print("  [ok] criterion 1: model beats static-copy (learns action-conditioned dynamics)")
    print("  [ok] criterion 2: correct trajectory beats shuffled (uses the condition)")


def main():
    print("Running synthetic world-model validation...")
    test_world_model_beats_static_and_uses_trajectory()
    print("\nSynthetic world-model validation PASSED.")


if __name__ == "__main__":
    main()
