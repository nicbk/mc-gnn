"""Config of the training stage (research/training/behavioural-cloning-recipe.md)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    """Behavioural-cloning hyperparameters (v0 recipe)."""

    # 15, not the recipe's 30: the gate's first run peaked at epochs 12-13 and
    # then overfitted; the best validation checkpoint is kept either way.
    epochs: int = 15
    batch_size: int = 64  # windows per optimiser step
    micro_batch: int = 16  # windows per forward pass (gradients accumulate); fits an L4
    lr: float = 3e-4
    weight_decay: float = 0.04
    warmup_steps: int = 500
    min_lr_fraction: float = 0.1
    grad_clip: float = 1.0
    task_dropout: float = 0.1
    # Training windows: random crops of this many decision steps (3.2 s). Every
    # GameWAM clip's event falls in its last step (tick 87), so full clips would
    # teach the policy that the last window position is "the event happens
    # now"; random crops break that link. Evaluation uses the same window.
    window_steps: int = 16
    seed: int = 0
    # Camera and menu-cursor head (mcgnn.camera): "joint" (VPT's 121 classes,
    # the v0 recipe), "factorised" (11 pitch + 11 yaw bins) or "flow" (flow
    # matching over each step's 4 ticks of continuous degrees).
    camera_head: str = "joint"
    # features/system2-graph: how grounded targets enter (mcgnn.fusion.FUSIONS;
    # "none" = no targets), and their training-time noise (mcgnn.targets.batch).
    fusion: str = "none"
    target_drop: float = 0.15
    target_shift: float = 0.5
    # E4-min (features/system2-graph/e4-design.md): a text instruction node
    # (mcgnn.instructions), labelled in hindsight from the next 1 s of camera
    # moves; whole ticks are dropped with this probability.
    instructions: bool = False
    instruction_drop: float = 0.3
    # Experiment 6 (user, 2026-11-03; mcgnn.graphs.command_drop): each training tick's
    # commands are dropped with this probability, their beliefs' edges redirected to the
    # action. 0 for every other arm.
    command_drop: float = 0.0
    instruction_skip: bool = False  # also straight to the action heads (mcgnn.policy)
    action_instructions: bool = False  # T3: a second slot, "Attack." / "Walk forward."
    # Fraction of training clips used (by a hash of the clip id): learning-curve arms.
    train_fraction: float = 1.0
    # Events whose clips are held out of training and validation entirely (E5: zombie,
    # the held-out mob; user, 2026-10-14), so a held-out test in the simulator is unseen.
    exclude_events: tuple[str, ...] = ()
    # Rounds of message passing in the graph module (PolicyConfig.graph_layers). E5's arms
    # B and C use 4 (user, 2026-10-15): with 2, only 34% of ticks had every patch route
    # Qwen drew reach the action (scripts/graph_reach.py; status.md, 2026-10-14).
    graph_layers: int = 2
    # Which part of Qwen's graph E5's arm reads (PolicyConfig.graph_view; graphs.views).
    graph_view: str = "full"
    # The base transformer's first token is DINOv3's CLS token instead of the learned task
    # token (PolicyConfig.cls_token; the proposal's runs, user, 2026-11-03). Needs the CLS
    # results of every extraction (stages.cls_extract).
    cls_token: bool = False
