"""Config of the online evaluation stage (research/benchmarks/task-suite.md)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalConfig:
    """Online evaluation in the simulator.

    The policy's context window is not set here: it is the training window,
    read from the checkpoint.
    """

    tasks: tuple[str, ...] = ("kill_entity:sheep", "craft_item:crafting_table")
    trials: int = 30  # per task, as in JARVIS-VLA
    workers: int = 8  # simulators running at once (16-core container)
    temperature: float = 1.0  # buttons: sample from the policy, as VPT does
    # Camera and menu cursor. For the flow head, the scale of the initial noise
    # (0 = deterministic). None = the same as ``temperature``.
    camera_temperature: float | None = None
    seed: int = 0  # evaluation seed: inventory quantities, mob offsets, action sampling
    # Each trial in its own Minecraft world (stages.evaluate.world_seed), instead of the
    # task's one fixed world seed, which JARVIS-VLA's released evaluator uses for every
    # trial (a fresh game per trial, so its fast-reset teleport never runs): with it,
    # all 30 trials start on the same terrain and differ only in the mob's offset and
    # the sampling. User, 2026-10-14. Changes the protocol: a result is comparable only
    # with others run the same way.
    vary_worlds: bool = False
    # E5: how many earlier ticks' choices Qwen's choose call is shown
    # (graphs.prompts.HISTORY_TICKS by default); 0 removes the command history and its
    # prompt paragraph, an evaluation-time ablation (user, 2026-10-14).
    system2_history_ticks: int = 3
    videos_per_task: int = 6  # first trials of each task are recorded as MP4
    # Run only these trial indices of each task (each with its usual seeds and world, and
    # recorded), e.g. to replay one trial on video; empty = trials 0 … trials - 1.
    trial_indices: tuple[int, ...] = ()
    # A worker silent this long (no frame, no result) is treated as hung: the
    # slowest healthy event is a fresh game launch, ~70-100 s on Modal.
    stall_seconds: int = 600
    # Tick budget per trial; None = each task's published cap (mcgnn.evaluation.tasks).
    # A longer budget still reports success within the published cap, from the same
    # trials (a trial is identical up to that tick), so the published comparison is kept
    # (research/benchmarks/task-suite.md, "Step caps", 2026-10-13).
    max_steps_override: int | None = None
    # System 2 (features/system2-graph): the pointer model that names targets for
    # graph-conditioned policies (mcgnn.system2), called every period_steps steps.
    # None = no pointer (targets stay empty).
    system2: str | None = None
    system2_period_steps: int = 5
    # How System 2 is asked (mcgnn.system2): "ground" tells it what to find on tasks
    # with a query in GROUND_QUERIES (E2b's protocol) and falls back to "plan" on the
    # others; "plan" lets it choose the entity and clicks itself (E2's protocol).
    system2_prompt: str = "ground"
    system2_narrow_rounds: int = 0  # Iterative Narrowing rounds after each grounding answer
    # E4-min (features/system2-graph/e4-design.md): system2_prompt "watch" uses
    # mcgnn.system2.Watcher (the frames since the last call plus a note). Policies
    # that read instructions need instruction_source "tracker" or "qwen".
    instruction_source: str | None = None  # "tracker", "qwen" or "none" (the blank control)
    # Classifier-free guidance on the instruction (mcgnn.guidance); 1 = none.
    instruction_guidance: float = 1.0
