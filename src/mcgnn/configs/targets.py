"""Config of the targets stage (features/system2-graph)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrackerConfig:
    """Thresholds of the feature tracker (cosine similarity of unit-norm DINOv3 tokens).

    Tuned on 2026-10-12 against SAM 2 masks of 40 training-player sheep clips
    (``scripts/tune_tracker.py``, 72 settings). Held-out (37 clips): the
    centroid lies in SAM's mask on 69% of the steps where SAM sees the sheep,
    against the 80% hoped for (features/system2-graph/status.md).
    """

    grow_sim: float = 0.5  # a neighbouring patch joins the target at this similarity
    keep_sim: float = 0.45  # the best nearby match must reach this, else the target is lost
    redetect_sim: float = 0.65  # a lost target is re-acquired anywhere above this
    search_radius: int = 3  # patches around the motion-compensated position
    max_patches: int = 40  # cap on a target's size (a mob at point-blank range)
    template_momentum: float = 0.8  # appearance memory: old template weight per step
    bearing_expiry_steps: int = 25  # 5 s at 5 Hz: an older dead-reckoned bearing is dropped
    # Subtract each frame's mean token before comparing: DINOv3 tokens share a
    # large common component, which made unrelated patches look alike (E0's
    # first run flooded to the size cap; features/system2-graph/status.md).
    centre: bool = True
    # A patch also needs this fraction of the seed patch's own similarity to join.
    grow_ratio: float = 0.0
    # Never pick the 2 x 2 patches under the crosshair as a match: the white "+"
    # overlay is in every frame there, so a template seeded on it can lock onto
    # the screen centre. They may still join a region grown from elsewhere.
    skip_crosshair: bool = False


@dataclass(frozen=True)
class TargetConfig:
    """How hindsight targets are delivered to the policy.

    ``period_steps`` is System 2's period: targets are refreshed every 5
    decision steps (1 s at 5 Hz) and tracked in between, as at evaluation.
    """

    period_steps: int = 5
    max_targets: int = 3  # one entity, or the next three menu clicks
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
