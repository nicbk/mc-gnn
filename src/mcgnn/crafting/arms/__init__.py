"""The five arms (C8) and their matched sizes.

``build(arm, th)`` returns a ``Policy``: one arm's encoder and the shared head
(``common.MoveHead``). Every arm has ``D`` width, ``HEADS`` heads and
``LAYERS`` rounds; its MLP width is set so all five have the parameter count of
arm 1 at MLP width ``2 * D`` (as the earlier experiments matched theirs,
``fabrics.matched_width``), within one MLP unit per round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.crafting.arms.common import MoveHead

if TYPE_CHECKING:
    from mcgnn.crafting.graph import Thresholds

ARMS = ("gps_plain", "gps_slot_ids", "gps_gine", "tconv", "json")
D, HEADS, LAYERS = 128, 4, 4


class Policy(nn.Module):
    def __init__(self, encoder: nn.Module, d: int):
        super().__init__()
        self.encoder, self.head = encoder, MoveHead(d)

    def forward(self, vectors, goal):
        return self.encoder(vectors, goal)

    def loss(self, vectors, goal, source, target):
        h, g = self.encoder(vectors, goal)
        return self.head.loss(h, g, source, target)

    def decide(self, vectors, goal):
        h, g = self.encoder(vectors, goal)
        return self.head.decide(h, g)


def _encoder(arm: str, width: int, th: Thresholds) -> nn.Module:
    from mcgnn.crafting.arms.gps import GPSArm
    from mcgnn.crafting.arms.json_seq import JSONArm
    from mcgnn.crafting.arms.tconv import TConvArm

    if arm == "gps_plain":
        return GPSArm(D, HEADS, LAYERS, width, th)
    if arm == "gps_slot_ids":
        return GPSArm(D, HEADS, LAYERS, width, th, slot_ids=True)
    if arm == "gps_gine":
        return GPSArm(D, HEADS, LAYERS, width, th, conv=True)
    if arm == "tconv":
        return TConvArm(D, HEADS, LAYERS, width, th)
    if arm == "json":
        return JSONArm(D, HEADS, LAYERS, width, th)
    raise ValueError(f"no arm {arm!r}")


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def matched_width(arm: str, th: Thresholds) -> int:
    target = count(_encoder("gps_plain", 2 * D, th))
    at1, at2 = count(_encoder(arm, 1, th)), count(_encoder(arm, 2, th))
    return max(1, 1 + round((target - at1) / (at2 - at1)))


def build(arm: str, th: Thresholds) -> Policy:
    return Policy(_encoder(arm, matched_width(arm, th), th), D)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
