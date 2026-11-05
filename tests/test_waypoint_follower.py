"""Known answers for the waypoint follower (``mcgnn.waypoint.follower``), on a stand-in for VPT.

The stand-in has VPT's attribute layout (``net.img_process``,
``net.recurrent_layer`` with ``q_layer`` / ``v_layer`` / ``k_layer`` linears,
``net.lastlayer.layer``); the real model is checked in the simulator image.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mcgnn.waypoint.follower import GOAL_FEATURES, LoRALinear, goal_features, make_follower, offsets

H = 16


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_layer, self.k_layer, self.v_layer = nn.Linear(H, H), nn.Linear(H, H), nn.Linear(H, H)

    def forward(self, x):
        return x + self.q_layer(x) * self.k_layer(x) + self.v_layer(x)


class _Last(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(H, H)

    def forward(self, x):
        return self.layer(x)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_process = nn.Linear(4, H)
        self.recurrent_layer = nn.Sequential(_Attention(), _Attention())
        self.lastlayer = _Last()

    def forward(self, x):
        return self.lastlayer(self.recurrent_layer(self.img_process(x)))


class _Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = _Net()

    def forward(self, x):
        return self.net(x)


def _follower():
    torch.manual_seed(0)
    policy = _Policy()
    injection, replaced = make_follower(policy, rank=2)
    return policy, injection, replaced


def test_lora_wraps_only_the_query_and_value_projections():
    _, _, replaced = _follower()
    assert replaced == ["0.q_layer", "0.v_layer", "1.q_layer", "1.v_layer"]


def test_only_lora_and_the_injection_train():
    policy, injection, _ = _follower()
    trainable = {n for n, p in policy.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.endswith((".a", ".b")) for n in trainable)
    assert all(p.requires_grad for p in injection.parameters())


def test_training_starts_from_vpt_exactly():
    import copy

    torch.manual_seed(1)
    x = torch.randn(2, 3, 4)
    plain = _Policy()
    policy = copy.deepcopy(plain)  # the same base weights
    injection, _ = make_follower(policy, rank=2)
    injection.goal = torch.randn(2, 3, GOAL_FEATURES)
    assert torch.allclose(policy(x), plain(x), atol=1e-6)  # B = 0 and the last MLP layer is 0


def test_the_goal_reaches_the_output_once_trained():
    policy, injection, _ = _follower()
    with torch.no_grad():
        injection.mlp[-1].weight.normal_()
    x = torch.randn(1, 2, 4)
    injection.goal = torch.zeros(1, 2, GOAL_FEATURES)
    base = policy(x)
    injection.goal = torch.ones(1, 2, GOAL_FEATURES)
    assert not torch.allclose(policy(x), base)


def test_lora_update_is_low_rank_and_scaled():
    base = nn.Linear(H, H)
    lora = LoRALinear(base, rank=2, alpha=4.0)
    with torch.no_grad():
        lora.b.normal_()
    x = torch.randn(5, H)
    delta = lora(x) - base(x)
    assert torch.allclose(delta, (x @ lora.a.T @ lora.b.T) * 2.0, atol=1e-5)
    assert torch.linalg.matrix_rank(lora.b @ lora.a) <= 2


@pytest.mark.parametrize(
    ("yaw", "dx", "dz", "forward", "right"),
    [(0, 0, 5, 5, 0), (0, -3, 0, 0, 3), (90, -4, 0, 4, 0), (180, 0, 2, -2, 0)],
)
def test_offsets_in_minecraft_s_frame(yaw, dx, dz, forward, right):
    here = np.array([[10.0, 64.0, 10.0, yaw, 0.0]])
    there = np.array([[10.0 + dx, 65.0, 10.0 + dz, 0.0, 0.0]])
    f, r, dy = offsets(here, there)
    assert f[0] == pytest.approx(forward, abs=1e-9)
    assert r[0] == pytest.approx(right, abs=1e-9)
    assert dy[0] == pytest.approx(1.0)


def test_goal_features_mark_that_a_goal_is_given():
    out = goal_features(np.array([3.0]), np.array([4.0]), np.array([0.0]))
    assert out.shape == (1, GOAL_FEATURES)
    assert out[0, 3] == pytest.approx(0.5)  # distance 5 / 10
    assert out[0, -1] == 1.0


def test_hindsight_goals_point_to_where_the_player_got_to():
    from mcgnn.waypoint.train_follower import CHUNK, GAP, chunk_goals

    ticks = 400
    pos = np.zeros((ticks, 5))
    pos[:, 2] = np.arange(ticks) * 0.2  # walking +z (yaw 0) at 0.2 blocks per tick
    feats, mask = chunk_goals(pos, 10, np.random.default_rng(0))
    assert feats.shape == (CHUNK, GOAL_FEATURES)
    assert mask.all()  # every tick of the chunk has a later goal tick
    forward_blocks = feats[:, 0] * 10
    assert (forward_blocks > 0).all()  # always ahead
    assert np.abs(feats[:, 1]).max() < 1e-9  # never to the side
    assert forward_blocks.max() <= GAP[1] * 0.2 + 1e-6  # no further than one gap


def test_ticks_without_a_later_goal_are_masked():
    from mcgnn.waypoint.train_follower import CHUNK, chunk_goals

    pos = np.zeros((CHUNK + 5, 5))
    _, mask = chunk_goals(pos, 0, np.random.default_rng(0))
    assert not mask.all()  # near the episode's end there is no goal tick left
