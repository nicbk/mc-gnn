"""A trained arm as an evaluation policy (``evaluate.Policy``).

At each decision it builds the observation the way training's table was built
(``features``, ``frames``):

- the frame the executor parked the cursor for, as the simulator renders it
  (an H.264 round trip, ``compress``, greyed sticks far more than the dataset's
  own compression did, 2026-11-06, so it is not used);
- its ``N_SLOTS`` slot crops, all clean (the cursor is parked);
- the held node: the crop of the slot its stack was picked up from, as that
  crop was at the pick-up decision, while a stack is held by the parser's rule
  (a pick-up until a put-down or an output take); else the training table's
  empty crop (``empty_crop.npy``);
- the crops' DINO vectors (``features.CropEncoder``, the same checkpoint),
  turned into item codes (``items.Items.assign``), and the template
  task text's vector (the table's ``goals.npz``).
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import numpy as np
import torch

from mcgnn.crafting.arms import build
from mcgnn.crafting.graph import Thresholds
from mcgnn.crafting.items import Items
from mcgnn.crafting.layout import GRID, HELD_NODE, HOTBAR, INVENTORY, OUTPUT, ROLES, crops

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.crafting.features import CropEncoder


def compress(frame: np.ndarray, crf: int = 23) -> np.ndarray:
    """``(360, 640, 3)`` uint8 through a one-frame H.264 (libx264, yuv420p) round trip."""
    import av

    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        s = out.add_stream("h264", rate=20, options={"crf": str(crf)})
        s.width, s.height, s.pix_fmt = frame.shape[1], frame.shape[0], "yuv420p"
        for p in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            out.mux(p)
        for p in s.encode():
            out.mux(p)
    buf.seek(0)
    with av.open(buf) as inp:
        return next(inp.decode(video=0)).to_ndarray(format="rgb24")


class LearnedPolicy:
    """A trained arm as an ``evaluate.Policy`` (module docstring)."""

    def __init__(self, checkpoint: Path, table: Path, encoder: CropEncoder, device: str = "cpu"):
        """Load the arm's checkpoint and the table's thresholds, goals, empty crop and items.

        ``encoder`` embeds crops on ``device``.
        """
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        self.th = Thresholds.load(table)
        self.policy = build(state["arm"], self.th).to(device).eval()
        self.policy.load_state_dict(state["policy"])
        goals = np.load(table / "goals.npz")
        self.goal_of = {str(t): v for t, v in zip(goals["texts"], goals["vectors"], strict=True)}
        self.empty = np.load(table / "empty_crop.npy")
        self.items = Items.load(table / "items.npz")
        self.encoder, self.device = encoder, device
        self.cache: dict[bytes, np.ndarray] = {}
        self.log: list[dict] = []

    def _vectors(self, all_crops: np.ndarray) -> np.ndarray:
        """DINO vectors of ``all_crops``, cached by their bytes.

        The simulator renders an unchanged slot with the same pixels every time,
        so after the first decision of a trial nearly every crop is a hit (the
        encoder on the evaluation's CPU was the slowest step, 2026-11-07).
        """
        keys = [c.tobytes() for c in all_crops]
        new = [i for i, k in enumerate(keys) if k not in self.cache]
        if new:
            for i, v in zip(new, self.encoder(all_crops[new]), strict=True):
                self.cache[keys[i]] = v
        return np.stack([self.cache[k] for k in keys])

    def start(self, task_text: str) -> None:
        """Begin a trial.

        look up the stored goal vector of ``task_text`` and clear the held crop.
        """
        if task_text not in self.goal_of:
            raise KeyError(f"no stored vector for {task_text!r}")
        self.goal = torch.from_numpy(self.goal_of[task_text]).float()[None].to(self.device)
        self.held: np.ndarray | None = None

    @torch.no_grad()
    def decide(self, frame: np.ndarray, cursor) -> tuple[int, int]:
        """The arm's greedy ``(source, target)`` for ``frame`` ``(360, 640, 3)`` uint8.

        ``-1, -1`` is stop. Updates the held crop by the parser's rule.
        """
        slot_crops = crops(frame)
        held = self.held if self.held is not None else self.empty
        all_crops = np.concatenate([slot_crops, held[None]])
        codes = self.items.output_rule(self.items.assign(self._vectors(all_crops), all_crops))
        vectors = torch.from_numpy(self.items.centres[codes]).float()[None].to(self.device)
        src, tgt = (int(x) for x in self.policy.decide(vectors, self.goal))
        if src >= 0 and src != HELD_NODE and ROLES[src] != OUTPUT and ROLES[tgt] == GRID:
            self.held = slot_crops[src].copy()  # a pick-up (parser's rule)
        elif src == HELD_NODE and tgt >= 0 and ROLES[tgt] in (INVENTORY, HOTBAR):
            self.held = None  # put down
        elif src >= 0 and ROLES[src] == OUTPUT:
            self.held = None
        self.log.append({"source": src, "target": tgt})
        return src, tgt


def save(policy: torch.nn.Module, arm: str, record: dict, path: Path) -> None:
    """Write ``path`` (arm name, weights and run record) and the record as JSON beside it."""
    torch.save({"arm": arm, "policy": policy.state_dict(), "record": record}, path)
    path.with_suffix(".json").write_text(json.dumps(record, indent=1))
