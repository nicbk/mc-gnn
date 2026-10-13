"""Tracking targets between System 2 calls with DINOv3 patch features.

The tracker works on the same frozen tokens the policy reads (one 18 × 32
grid of DINOv3 patch tokens per 5 Hz step), so it costs almost nothing at
training or evaluation time. It follows DINOv3's own video-segmentation
protocol in spirit: a target is a set of patches, and it is carried to the
next frame by cosine similarity between patch features in a spatial
neighbourhood (arXiv 2508.10104, App. D.5).

A target set holds ``max_targets`` slots, each with a kind:

- ``KIND_ENTITY``: something in the world (a mob, a block). Tracked every
  step; when it leaves the view its **bearing** (the camera move that would
  centre it) is dead-reckoned from the camera's own moves, and a match
  anywhere in the frame re-acquires it.
- ``KIND_GUI``: a point in an open menu (the next click). Menus do not move,
  so it stays where System 2 put it until the next call.

Training (``mcgnn.targets.hindsight``) and evaluation drive this same class,
so targets reach the policy the same way in both; only the source of the
points differs (the clip's future against System 2).

**Gated by System 2** (``reacquire=False``, evaluation with a ``Watcher``):
the tracker only follows what System 2 confirmed. It never re-acquires a lost
target on its own (the anywhere-in-view match can lock onto a different
object, which the policy then turns toward), and System 2's "not in view"
clears it (``lose``). It is re-seeded only where System 2 next sees the
target. Its dead-reckoned bearing is then always from a confirmed sighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from mcgnn.features.encoders import COLS, ROWS, TOKENS_PER_STEP
from mcgnn.targets.geometry import (
    FRAME_H,
    FRAME_W,
    bearing_of_point,
    centre_patches,
    patch_centres,
    patch_of_point,
    point_of_bearing,
)

if TYPE_CHECKING:
    from mcgnn.configs.targets import TrackerConfig

KIND_NONE, KIND_ENTITY, KIND_GUI = 0, 1, 2
N_KINDS = 3


_CENTRES = torch.from_numpy(patch_centres())  # (576, 2) [x, y] px


def _dilate(mask: torch.Tensor) -> torch.Tensor:
    """``(576,)`` bool → the mask grown by one patch in all 8 directions."""
    grid = mask.view(1, 1, ROWS, COLS).float()
    return (F.max_pool2d(grid, 3, stride=1, padding=1) > 0).view(-1)


def _window(centre: int, radius: int) -> torch.Tensor:
    """``(576,)`` bool: patches within ``radius`` rows and columns of patch ``centre``."""
    r, c = divmod(centre, COLS)
    rows = torch.arange(ROWS)[:, None]
    cols = torch.arange(COLS)[None, :]
    return (((rows - r).abs() <= radius) & ((cols - c).abs() <= radius)).view(-1)


def grow_region(
    sim: torch.Tensor, seeds: list[int], grow_sim: float, max_patches: int
) -> torch.Tensor:
    """Patches connected to ``seeds`` whose similarity is at least ``grow_sim``.

    Args:
        sim: ``(576,)`` cosine similarity of every patch to the target's template.
        seeds: patch indices the region starts from (always included).
        grow_sim: the similarity a connected patch needs to join.
        max_patches: the region's size cap.

    Returns:
        ``(576,)`` bool mask of at most ``max_patches`` patches.
    """
    mask = torch.zeros(TOKENS_PER_STEP, dtype=torch.bool)
    mask[seeds] = True
    eligible = sim >= grow_sim
    while int(mask.sum()) < max_patches:
        frontier = _dilate(mask) & ~mask & eligible
        n = int(frontier.sum())
        if n == 0:
            break
        room = max_patches - int(mask.sum())
        if n > room:  # keep the most similar of the frontier
            scores = torch.where(frontier, sim, torch.full_like(sim, -2.0))
            frontier = torch.zeros_like(frontier)
            frontier[scores.topk(room).indices] = True
        mask |= frontier
    return mask


def centroid(mask: torch.Tensor) -> tuple[float, float]:
    """``(x, y)`` pixel centre of the patches in ``mask`` (which must not be empty)."""
    xy = _CENTRES[mask].mean(0)
    return float(xy[0]), float(xy[1])


@dataclass
class Slot:
    """One target's state. ``mask`` is empty when the target is not in view."""

    kind: int = KIND_NONE
    mask: torch.Tensor = field(
        default_factory=lambda: torch.zeros(TOKENS_PER_STEP, dtype=torch.bool)
    )
    template: torch.Tensor | None = None  # (D,) unit vector, entities only
    point: tuple[float, float] | None = None  # GUI targets: the pixel System 2 gave
    bearing: tuple[float, float] | None = None  # (pitch, yaw) degrees; None = unknown
    age: int = 0  # steps since last seen (entities)

    @property
    def visible(self) -> bool:
        """Whether the target is in view (entities) or set (GUI)."""
        return self.kind != KIND_NONE and bool(self.mask.any())


class TargetSet:
    """The targets of one episode, refreshed by System 2 and tracked step by step."""

    def __init__(self, max_targets: int, cfg: TrackerConfig, reacquire: bool = True):
        """Start with every slot empty.

        ``reacquire`` False: a lost entity is never re-acquired by appearance
        alone, only by ``refresh`` (see the module docstring, "Gated").
        """
        self.cfg = cfg
        self.reacquire = reacquire
        self.slots = [Slot() for _ in range(max_targets)]
        self._pickable = torch.ones(TOKENS_PER_STEP, dtype=torch.bool)  # (576,)
        if cfg.skip_crosshair:
            self._pickable[centre_patches()] = False

    # -- System 2 ticks ---------------------------------------------------------------------
    def refresh(
        self,
        feats: torch.Tensor,
        entity: tuple[float, float] | None,
        clicks: list[tuple[float, float]],
    ) -> None:
        """Apply System 2's answer for the current frame.

        Args:
            feats: ``(576, D)`` unit-norm tokens of the current frame.
            entity: pixel of the entity to act on, or None if System 2 sees
                none. None keeps the tracker's current state (still tracked,
                or dead-reckoned if out of view).
            clicks: the next menu clicks, in order (at most ``max_targets``).
                Given clicks replace every slot; none clears the menu targets.
        """
        if clicks:
            self.slots = [Slot() for _ in self.slots]
            for slot, (x, y) in zip(self.slots, clicks, strict=False):
                slot.kind, slot.point = KIND_GUI, (x, y)
                slot.mask[patch_of_point(x, y)] = True
            return
        for i, slot in enumerate(self.slots):
            if slot.kind == KIND_GUI:
                self.slots[i] = Slot()
        if entity is not None:
            self._seed(self.slots[0], feats, [patch_of_point(*entity)])

    def lose(self) -> None:
        """System 2 says the entity is not in view: clear its mask, keep its bearing.

        The bearing (from the last sighting) is dead-reckoned from here on, as
        when the tracker loses it itself. A target that is already out of view
        is unchanged.
        """
        for slot in self.slots:
            if slot.kind == KIND_ENTITY and slot.visible:
                slot.mask = torch.zeros_like(slot.mask)
                slot.age = 1

    def seed_entity(self, feats: torch.Tensor, seeds: list[int]) -> None:
        """Start tracking an entity in slot 0 from explicit seed patches (hindsight)."""
        self._seed(self.slots[0], feats, seeds)

    def _threshold(self, sim: torch.Tensor, best: int) -> float:
        """The similarity a patch needs to join a region grown from ``best``."""
        return max(self.cfg.grow_sim, self.cfg.grow_ratio * float(sim[best]))

    def _seed(self, slot: Slot, feats: torch.Tensor, seeds: list[int]) -> None:
        template = F.normalize(feats[seeds].mean(0), dim=0)
        sim = feats @ template
        best = seeds[int(sim[seeds].argmax())]
        slot.kind = KIND_ENTITY
        slot.template = template
        slot.mask = grow_region(sim, [best], self._threshold(sim, best), self.cfg.max_patches)
        slot.bearing = bearing_of_point(*centroid(slot.mask))
        slot.age = 0

    # -- every step ---------------------------------------------------------------------------
    def advance(self, feats: torch.Tensor, camera_delta: tuple[float, float]) -> None:
        """Carry entity targets to a new frame.

        Args:
            feats: ``(576, D)`` unit-norm tokens of the new frame.
            camera_delta: (pitch, yaw) degrees the camera turned between the
                previous frame and this one (negated when tracking backward).
        """
        for slot in self.slots:
            if slot.kind == KIND_ENTITY:
                self._track(slot, feats, camera_delta)

    def _track(self, slot: Slot, feats: torch.Tensor, delta: tuple[float, float]) -> None:
        cfg = self.cfg
        assert slot.template is not None
        sim = feats @ slot.template
        predicted = None
        if slot.bearing is not None:
            predicted = (slot.bearing[0] - delta[0], slot.bearing[1] - delta[1])
        best: int | None = None
        if slot.visible and predicted is not None:
            x, y = point_of_bearing(*predicted)
            if -0.5 * FRAME_W < x < 1.5 * FRAME_W and -0.5 * FRAME_H < y < 1.5 * FRAME_H:
                near = _window(patch_of_point(x, y), cfg.search_radius) | _dilate(slot.mask)
                local = torch.where(near & self._pickable, sim, torch.full_like(sim, -2.0))
                if float(local.max()) >= cfg.keep_sim:
                    best = int(local.argmax())
        anywhere = torch.where(self._pickable, sim, torch.full_like(sim, -2.0))
        # Anywhere in view: re-acquiring a lost target, or a jump within the view. Gated
        # (reacquire False), only the local match near the predicted position counts.
        if best is None and self.reacquire and float(anywhere.max()) >= cfg.redetect_sim:
            best = int(anywhere.argmax())
        if best is None:  # out of view: keep a dead-reckoned bearing for a while
            slot.mask = torch.zeros_like(slot.mask)
            slot.age += 1
            slot.bearing = predicted if slot.age <= cfg.bearing_expiry_steps else None
            return
        slot.mask = grow_region(sim, [best], self._threshold(sim, best), cfg.max_patches)
        seen = F.normalize(feats[slot.mask].mean(0), dim=0)
        m = cfg.template_momentum
        slot.template = F.normalize(m * slot.template + (1 - m) * seen, dim=0)
        slot.bearing = bearing_of_point(*centroid(slot.mask))
        slot.age = 0

    # -- what the policy reads ----------------------------------------------------------------
    def observe(self) -> dict[str, npt.NDArray]:
        """The slots as arrays (one row per slot), the layout of ``TARGET_FIELDS``."""
        k = len(self.slots)
        out = empty_targets(k)
        for i, slot in enumerate(self.slots):
            out["kind"][i] = slot.kind
            if slot.kind == KIND_NONE:
                continue
            out["mask"][i] = slot.mask.numpy()
            out["visible"][i] = slot.visible
            out["age"][i] = min(slot.age, 32767)
            if slot.bearing is not None:
                out["has_bearing"][i] = True
                out["bearing"][i] = slot.bearing
            if slot.visible:
                x, y = slot.point if slot.kind == KIND_GUI and slot.point else centroid(slot.mask)
                out["screen"][i] = (2 * x / FRAME_W - 1, 2 * y / FRAME_H - 1)
        return out


# Per-step, per-slot arrays the targets stage stores and the policy reads.
TARGET_FIELDS: dict[str, tuple[type, tuple[int, ...]]] = {
    "kind": (np.int8, ()),
    "mask": (np.bool_, (TOKENS_PER_STEP,)),
    "visible": (np.bool_, ()),
    "has_bearing": (np.bool_, ()),
    "bearing": (np.float32, (2,)),  # (pitch, yaw) degrees
    "age": (np.int16, ()),
    "screen": (np.float32, (2,)),  # (x, y) in [-1, 1], when visible
}


def empty_targets(k: int, steps: int | None = None) -> dict[str, npt.NDArray]:
    """Zeroed target arrays for ``k`` slots (with a leading ``steps`` axis if given)."""
    lead = (k,) if steps is None else (steps, k)
    return {
        name: np.zeros(lead + shape, dtype=dtype) for name, (dtype, shape) in TARGET_FIELDS.items()
    }


def step_camera(
    actions: npt.NDArray[np.floating], ticks: int, n_steps: int
) -> npt.NDArray[np.float32]:
    """``(n_steps, 2)`` (pitch, yaw) degrees turned during each step (sum of its ticks)."""
    deg = np.asarray(actions[: n_steps * ticks, 0:2], dtype=np.float32)
    return deg.reshape(n_steps, ticks, 2).sum(1)


def normalise_tokens(tokens: torch.Tensor, centre: bool = True) -> torch.Tensor:
    """``(..., 576, D)`` tokens → unit-norm float32 (the tracker's input).

    With ``centre``, each frame's mean token is subtracted first, so that the
    similarity measures what distinguishes a patch within its frame.
    """
    x = tokens.float()
    if centre:
        x = x - x.mean(dim=-2, keepdim=True)
    return F.normalize(x, dim=-1)
