"""The acting agent: frozen encoder + trained policy + VPT action decoding.

At each 5 Hz decision step the agent encodes the newest frame, appends it to
that episode's feature history, runs the policy over the last
``window_steps`` steps (the training window, stored in the checkpoint), and
samples one action for each of the next ``ticks_per_step`` 20 Hz ticks from
the last step's outputs. This mirrors training, where each window position
sees the frames up to its own step and predicts that step's ticks.

Buttons are sampled at ``temperature``. The camera (and menu cursor) depends
on the checkpoint's camera head (``mcgnn.camera``), sampled at
``camera_temperature``:

- ``joint``: one of 121 classes per tick;
- ``factorised``: a pitch bin and a yaw bin per tick, sampled separately;
- ``flow``: the step's 4 ticks generated together as continuous degrees,
  from noise scaled by ``camera_temperature`` (0 is deterministic).

The camera moves only on ticks whose button class turns it on (VPT's camera
meta-action), exactly as in training.

**Grounded targets** (features/system2-graph). If the checkpoint has a graph
(``fusion`` other than ``"none"``), each slot also keeps a ``TargetSet``.
Every ``period_steps`` steps the System 2 ``pointer`` (e.g.
``mcgnn.system2.Pointer``) sees the current frame and names the entity to act
on and the next menu clicks; in between, the targets are tracked on the same
DINOv3 tokens the policy reads, using the camera moves the agent itself sent.
That is exactly how the training targets were delivered
(``mcgnn.targets.hindsight``). Without a pointer the targets stay empty.

**Instructions** (E4-min, features/system2-graph/e4-design.md). If the
checkpoint reads instructions, each System 2 tick also sets the step's text
instruction (``mcgnn.instructions``), held until the next tick as in
training. ``instruction_source`` chooses where it comes from, with the same
mapping thresholds as the training labels:

- ``"tracker"``: slot 0's bearing (in view, or dead-reckoned out of view);
- ``"qwen"``: the ``mcgnn.system2.Watcher`` answer where it sees the target
  (centre it; "Attack." if its box is tall enough, else "Walk forward.").
  Where it does not, ``mcgnn.evaluation.search``: turn toward a fresh exit
  Qwen reports, or toward the last confirmed bearing, then keep sweeping
  that way for a full turn;
- ``"none"``: every instruction blank (the control that isolates the
  instructions from the rest of the instruction-trained policy).

``guidance`` above 1 applies classifier-free guidance on the instruction
(``mcgnn.guidance``).

**With a ``Watcher`` as the pointer** (every E4 arm), the arms share the same
watch call, so they differ only in the policy and the instruction source,
and System 2 is authoritative over the tracker (``TargetSet`` with
``reacquire=False``): the tracker follows only what Qwen confirmed, Qwen's
"not in view" clears it, and it never locks onto another object by
appearance alone. A Qwen note that reports an exit with no recent sighting is
stale and is cleared, for every arm, so it cannot lock in (in the T2 sanity
run the note said "went out of view on the left" for 14 ticks, and Qwen,
believing it, never pointed again).

Every decision step is logged per slot (``step_log``: the tracked target,
Qwen's answer on ticks, the instruction and the sampled action), for
``scripts/overlay_video.py``.

Several simulators are served at once; each is a *slot* with its own
history and its own sampling generator, derived from the trial's seed, so
which trials share a batch does not change the random draws (AGENTS.md, "An
order you did not choose …"). The bf16 encoder's numerics vary slightly
with batch size, so a sampled action can still differ in rare cases; the
simulator itself is not bit-deterministic either.

**Qwen's graphs** (E5, features/system2-graph/e5-evaluation.md). A
checkpoint whose ``fusion`` is one of ``mcgnn.qwen_fusion.QWEN_ARMS`` reads
no task token, targets or instructions: ``live``
(``mcgnn.evaluation.live_graphs.LiveGraphs``) runs System 2 for every slot
(belief and choose calls every ``period_steps`` steps, batched across the
slots at a tick) and gives the policy each step's held graph, built by the
training code. ``act`` then needs each slot's menu state as well as its frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mcgnn.actions import VPTActionCodec
from mcgnn.camera import N_BINS, CameraTables, decode_degrees
from mcgnn.configs.targets import TrackerConfig
from mcgnn.evaluation.search import Search
from mcgnn.features.cls import cls_and_patches
from mcgnn.features.encoders import FrozenEncoder
from mcgnn.features.quantize import roundtrip
from mcgnn.fusion import Targets
from mcgnn.guidance import guided
from mcgnn.policy import Policy, PolicyConfig
from mcgnn.qwen_fusion import QWEN_ARMS, TASK_TEXT_ARMS
from mcgnn.targets.tracker import TargetSet, centroid, normalise_tokens

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

    from mcgnn.evaluation.live_graphs import LiveGraphs

INSTRUCTION_SOURCES = ("tracker", "qwen", "none")


@dataclass
class _Slot:
    task_id: int
    event_key: str
    generator: torch.Generator
    history: list[torch.Tensor] = field(default_factory=list[torch.Tensor])  # each (T, D)
    targets: TargetSet | None = None
    target_history: list[dict[str, np.ndarray]] = field(default_factory=list)  # each (K, ...)
    steps: int = 0  # decision steps taken so far
    last_camera: tuple[float, float] = (0.0, 0.0)  # degrees turned during the last step
    recent_frames: list[Any] = field(default_factory=list)  # the last period_steps frames
    memory: str = ""  # System 2's note from its last watch call
    exit_side: str | None = None  # from the last watch call
    seen_point: tuple[float, float] | None = None  # the last watch call's point (pixels)
    seen_box: tuple[float, float, float, float] | None = None  # ... and its box
    absent: bool = False  # the last watch call said the target is not in view
    watch_valid: bool = True  # the last watch answer parsed as the JSON asked for
    search: Search = field(default_factory=Search)
    # Held between System 2 ticks (mcgnn.instructions; 0 = none): one phrase index, or
    # (camera, action) for two-slot policies.
    instruction: Any = 0
    instruction_history: list[Any] = field(default_factory=list)
    instruction_log: list[tuple[int, Any, str]] = field(default_factory=list)  # (step, id(s), note)
    step_log: list[dict[str, Any]] = field(default_factory=list)  # one row per decision step


class Agent:
    """Serve actions for several concurrent episodes from one policy checkpoint."""

    def __init__(
        self,
        policy_path: Path,
        encoder_name: str,
        device: torch.device,
        temperature: float,
        camera_temperature: float | None = None,
        pointer: Any | None = None,
        period_steps: int = 5,
        tracker: TrackerConfig | None = None,
        instruction_source: str | None = None,
        guidance: float = 1.0,
        live: LiveGraphs | None = None,
    ):
        """Load the checkpoint written by ``mcgnn.stages.train`` and its encoder.

        ``camera_temperature`` defaults to ``temperature``. ``pointer`` is
        System 2 (``point(frames, event_keys)``, see the module docstring),
        called every ``period_steps`` steps; ``tracker`` must match the
        training targets' ``TargetConfig.tracker``. ``instruction_source``
        (``"tracker"`` or ``"qwen"``) is required, and only allowed, when
        the checkpoint reads instructions; ``"qwen"`` needs a ``Watcher``.
        ``guidance``: classifier-free guidance scale on the instruction (1 = none).
        ``live``: Qwen's graphs, required by (and only allowed for) an E5 checkpoint.
        """
        checkpoint = torch.load(policy_path, map_location=device)
        self.cfg = PolicyConfig(**checkpoint["config"])
        self.policy = Policy(self.cfg).to(device).eval()
        self.policy.load_state_dict(checkpoint["policy"])
        self.vocab: list[str] = checkpoint["vocab"]
        self.encoder = FrozenEncoder(encoder_name, device)
        self.codec = VPTActionCodec()
        self.device = device
        self.context_steps: int = checkpoint["window_steps"]
        self.temperature = temperature
        self.camera_temperature = temperature if camera_temperature is None else camera_temperature
        self.tables = CameraTables.build()
        self.slots: dict[int, _Slot] = {}
        self.pointer = pointer
        self.period_steps = period_steps
        self.tracker_cfg = tracker or TrackerConfig()
        self.pointer_calls = 0
        self.pointer_seconds = 0.0
        if self.cfg.instructions != (instruction_source is not None):
            raise ValueError(
                f"instruction_source {instruction_source!r} does not fit a checkpoint with "
                f"instructions={self.cfg.instructions}"
            )
        if instruction_source not in (None, *INSTRUCTION_SOURCES):
            raise ValueError(f"unknown instruction_source {instruction_source!r}")
        if instruction_source == "qwen" and not hasattr(pointer, "watch"):
            raise ValueError("instruction_source 'qwen' needs a Watcher as the pointer")
        if guidance != 1.0 and not self.cfg.instructions:
            raise ValueError("guidance needs a checkpoint that reads instructions")
        self.instruction_source = instruction_source
        self.guidance = guidance
        # A Watcher is authoritative over the tracker (module docstring).
        self.gated = hasattr(pointer, "watch")
        self.qwen = self.cfg.fusion in QWEN_ARMS
        if self.qwen != (live is not None):
            raise ValueError(f"fusion {self.cfg.fusion!r} and live graphs {live} do not fit")
        if live is not None and live.view != self.cfg.graph_view:
            raise ValueError(f"live graphs give the {live.view!r} view, the checkpoint was "
                             f"trained on {self.cfg.graph_view!r}")  # fmt: skip
        if self.qwen and pointer is not None:
            raise ValueError("an E5 checkpoint reads Qwen's graphs, not a pointer's targets")
        self.live = live
        if live is not None:
            live.task_text = self.cfg.fusion in TASK_TEXT_ARMS  # experiment 6's backup task node
        self.targeted = self.cfg.fusion not in ("none", *QWEN_ARMS)  # E1-E4 grounded targets

    def start(self, slot: int, event_key: str, sampling_seed: int) -> None:
        """Begin a new episode in ``slot`` for task ``event_key``.

        An E5 policy has no task token (index 0, "<none>"): the task reaches
        it only through Qwen's nodes, so any task can be given, held-out ones
        included.
        """
        if self.live is not None:
            self.live.start(slot, event_key, f"{event_key}#{sampling_seed}")
        elif event_key not in self.vocab:
            raise KeyError(f"task {event_key!r} was not in the training data: {self.vocab}")
        generator = torch.Generator(device=self.device).manual_seed(sampling_seed)
        targets = None
        if self.targeted:
            targets = TargetSet(self.cfg.max_targets, self.tracker_cfg, reacquire=not self.gated)
        from mcgnn.system2 import NO_MEMORY

        self.slots[slot] = _Slot(
            task_id=0 if self.live is not None else self.vocab.index(event_key),
            event_key=event_key,
            generator=generator,
            targets=targets,
            memory=NO_MEMORY,
        )

    @torch.inference_mode()
    def act(
        self, frames: dict[int, npt.NDArray[np.uint8]], menus: dict[int, bool] | None = None
    ) -> dict[int, list[dict[str, Any]]]:
        """Next ``ticks_per_step`` env actions for each slot.

        Args:
            frames: slot -> ``(H, W, 3)`` uint8 RGB frame at the start of the step.
            menus: slot -> whether a menu is open then (the simulator's
                ``isGuiOpen``); needed with live graphs (Qwen's slot letters).

        Returns:
            slot -> list of ``ticks_per_step`` MineRL env action dicts.
        """
        slots = sorted(frames)
        # The same int8 round trip as the cached training tokens (mcgnn.features.quantize).
        stacked = np.stack([frames[s] for s in slots])
        if self.cfg.cls_token:
            # DINOv3's CLS as token 0, as training's batches hold it (stages.cls_extract):
            # the same forward pass, each token quantised with its own scale.
            cls, patches = cls_and_patches(self.encoder, stacked)
            features = roundtrip(torch.cat([cls[:, None], patches], dim=1))  # (N, 1 + T, D)
        else:
            features = roundtrip(self.encoder.patch_tokens(stacked))  # (N, T, D)
        if self.targeted:
            feats = normalise_tokens(features, self.tracker_cfg.centre).cpu()
            self._update_targets(slots, frames, feats)
        if self.live is not None:
            if menus is None:
                raise ValueError("live graphs need each slot's menu state")
            started = time.time()
            due = self.live.observe({s: frames[s] for s in slots}, {s: menus[s] for s in slots})
            self.pointer_calls += len(due)
            self.pointer_seconds += time.time() - started
        actions: dict[int, list[dict[str, Any]]] = {}
        for i, slot in enumerate(slots):
            state = self.slots[slot]
            state.history.append(features[i])
            del state.history[: -self.context_steps]
            window = torch.stack(state.history)[None]  # (1, S, 576, D); 577 with the CLS first
            task = torch.tensor([state.task_id], device=self.device)
            targets = self._window_targets(state) if state.targets is not None else None
            instruction = None
            if self.cfg.instructions:
                instruction = torch.tensor([state.instruction_history], device=self.device)
            graph = self.live.graph(slot, window.shape[1]) if self.live is not None else None
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                if graph is not None:
                    button_logits, camera_out = self.policy(window, task, graph=graph)
                elif instruction is not None:
                    button_logits, camera_out = guided(
                        self.policy, window, task, targets, instruction, self.guidance
                    )
                else:
                    button_logits, camera_out = self.policy(window, task, targets)
            buttons = self._sample(button_logits[0, -1].float(), state.generator, self.temperature)
            actions[slot] = self._decode(buttons.tolist(), camera_out[0, -1], state.generator)
            choice = self._choice_stats(button_logits[0, -1].float(), buttons, camera_out[0, -1])
            moves = [a.get("camera", (0.0, 0.0)) for a in actions[slot]]
            state.last_camera = (
                float(sum(float(m[0]) for m in moves)),
                float(sum(float(m[1]) for m in moves)),
            )
            self._log_step(slot, state, actions[slot], choice)
            state.steps += 1
        return actions

    def _update_targets(
        self, slots: list[int], frames: dict[int, npt.NDArray[np.uint8]], feats: torch.Tensor
    ) -> None:
        """Track each slot's targets to this frame; on System 2 ticks, ask the pointer.

        ``feats``: ``(N, 576, D)`` unit-norm tokens, in ``slots`` order (CPU).
        """
        import time

        due = []
        for i, slot in enumerate(slots):
            state = self.slots[slot]
            assert state.targets is not None
            if state.steps > 0:
                state.targets.advance(feats[i], state.last_camera)
                state.search.moved(state.last_camera[1])
            if self.pointer is not None and state.steps % self.period_steps == 0:
                due.append(i)
        for slot in slots:
            recent = self.slots[slot].recent_frames
            recent.append(frames[slot])
            del recent[: -self.period_steps]
        if due:
            started = time.time()
            if hasattr(self.pointer, "watch"):  # E4-min: frames since the last call + a note
                answers = self._watch([slots[i] for i in due])
            else:
                answers = self.pointer.point(
                    [frames[slots[i]] for i in due], [self.slots[slots[i]].event_key for i in due]
                )
            self.pointer_calls += len(due)
            self.pointer_seconds += time.time() - started
            for i, (entity, clicks) in zip(due, answers, strict=True):
                state = self.slots[slots[i]]
                assert state.targets is not None
                state.targets.refresh(feats[i], entity, list(clicks))
                if self.gated and state.absent:  # Qwen: not in view, whatever the tracker says
                    state.targets.lose()
        for i, slot in enumerate(slots):
            state = self.slots[slot]
            assert state.targets is not None
            observed = state.targets.observe()
            if self.gated and state.targets.slots[0].visible:  # a confirmed sighting
                state.search.seen(state.steps)
            state.target_history.append(observed)
            del state.target_history[: -self.context_steps]
            if self.instruction_source is not None:
                if i in due:
                    state.instruction = self._instruction(state, observed)
                    state.instruction_log.append((state.steps, state.instruction, state.memory))
                state.instruction_history.append(state.instruction)
                del state.instruction_history[: -self.context_steps]

    def _watch(
        self, slots: list[int]
    ) -> list[tuple[tuple[float, float] | None, list[tuple[float, float]]]]:
        """Ask the ``Watcher`` about each slot's recent frames; keep its note and exit side."""
        from mcgnn.system2 import NO_MEMORY, WATCH_FRAMES

        clips = []
        for slot in slots:
            recent = self.slots[slot].recent_frames
            # Evenly spaced over the frames since the last call, oldest first; at the
            # start of an episode the first frame is repeated.
            idx = np.linspace(0, len(recent) - 1, WATCH_FRAMES).round().astype(int)
            clips.append([recent[j] for j in idx])
        answers = self.pointer.watch(
            clips,
            [self.slots[s].event_key for s in slots],
            [self.slots[s].memory for s in slots],
        )
        out = []
        for slot, answer in zip(slots, answers, strict=True):
            state = self.slots[slot]
            state.memory, state.exit_side = answer.memory, answer.exit_side
            state.seen_point, state.seen_box = answer.point, answer.box
            state.absent = answer.valid and answer.point is None
            state.watch_valid = answer.valid
            # Qwen's note must not lock in, whatever the arm (every arm's targets come from
            # this call): an exit reported with no sighting in the last period is a stale
            # note, so the exit is dropped and the note cleared, and Qwen looks afresh.
            if answer.exit_side is not None and not state.search.recent(
                state.steps, self.period_steps
            ):
                state.exit_side, state.memory = None, NO_MEMORY
            out.append((answer.point, []))
        return out

    def _instruction(self, state: _Slot, observed: dict[str, np.ndarray]) -> Any:
        """This tick's instruction(s) from the configured source (``mcgnn.instructions``).

        Two-slot policies also get an action: "Attack." when the target is at
        the crosshair and close, "Walk forward." when it is seen elsewhere
        (``action_instruction``), from the same source's view of the target.
        """
        from mcgnn.instructions import NONE, action_instruction, close_enough
        from mcgnn.targets.tracker import KIND_ENTITY

        if self.instruction_source == "none":
            return NONE if self.cfg.instruction_slots == 1 else (NONE, NONE)
        camera = self._camera_instruction(state, observed)
        if self.cfg.instruction_slots == 1:
            return camera
        slot0 = state.targets.slots[0] if state.targets is not None else None
        if self.instruction_source == "tracker":
            seen = slot0 is not None and slot0.kind == KIND_ENTITY and slot0.visible
            point = centroid(slot0.mask) if seen else None
            close = close_enough(None, int(slot0.mask.sum()) if seen else None)
        else:
            point, close = state.seen_point, close_enough(state.seen_box, None)
        return (camera, action_instruction(point, close))

    def _camera_instruction(self, state: _Slot, observed: dict[str, np.ndarray]) -> int:
        """This tick's camera instruction from the configured source."""
        from mcgnn.instructions import instruction_from_targets, instruction_from_view
        from mcgnn.targets.tracker import KIND_ENTITY

        if self.instruction_source == "tracker":
            return instruction_from_targets(observed)
        # "qwen": centre what the watch call sees; otherwise search (mcgnn.evaluation.search)
        # with Qwen's exit side and the gated tracker's bearing of the last confirmed sighting.
        if state.seen_point is not None:
            return instruction_from_view(state.seen_point, None)
        bearing = None
        if int(observed["kind"][0]) == KIND_ENTITY and bool(observed["has_bearing"][0]):
            bearing = (float(observed["bearing"][0][0]), float(observed["bearing"][0][1]))
        return state.search.instruction(state.steps, self.period_steps, bearing, state.exit_side)

    def _choice_stats(
        self, button_logits: torch.Tensor, buttons: torch.Tensor, camera_out: torch.Tensor
    ) -> dict[str, list[Any]]:
        """How sure the policy was of each tick's action (computed from what it already output).

        ``button_logits``: ``(ticks, classes)``; ``buttons``: ``(ticks,)`` the
        sampled classes. Per tick: the sampled button class, its probability
        and the distribution's entropy (nats), at temperature 1. With the
        joint camera head (``camera_out`` ``(ticks, classes)`` logits), also
        the camera distribution's entropy and its largest probability (the
        sampled camera class is not kept by ``_decode``; its degrees are in
        the action).
        """
        probs = torch.softmax(button_logits, dim=-1)  # (ticks, classes)
        chosen = probs.gather(-1, buttons[:, None].to(probs.device))[:, 0]
        # Probabilities to 4 significant figures: among 8,641 classes a chosen one can be far
        # below 1e-4, which 4 decimal places would log as 0.
        out: dict[str, list[Any]] = {
            "button_class": buttons.tolist(),
            "button_p": [_significant(v) for v in chosen],
            "button_entropy": [round(float(v), 4) for v in _entropy(probs)],
        }
        if self.cfg.camera_head == "joint":
            camera = torch.softmax(camera_out.float(), dim=-1)
            out["camera_entropy"] = [round(float(v), 4) for v in _entropy(camera)]
            out["camera_p_max"] = [_significant(v) for v in camera.max(-1).values]
        return out

    def _log_step(
        self,
        slot: int,
        state: _Slot,
        actions: list[dict[str, Any]],
        choice: dict[str, list[Any]] | None = None,
    ) -> None:
        """Append this step's row to ``state.step_log`` (JSON-ready).

        ``target``: slot 0 as the policy sees it (visible, centre in pixels,
        patches, bearing in degrees); ``qwen``: the watch answer, on System 2
        ticks only; ``instruction``: the held instruction; ``action``: the
        camera turned (degrees) and the share of the step's ticks holding
        attack, forward and the inventory key; ``ticks``: every tick's whole
        action (the keys held, and the camera in degrees); ``policy``: how
        sure the policy was of them (``_choice_stats``).
        """
        row: dict[str, Any] = {"step": state.steps}
        if self.live is not None:
            row["qwen"] = self.live.log(slot)
        if state.targets is not None:
            t = state.targets.slots[0]
            row["target"] = {
                "visible": t.visible,
                "xy": [round(v, 1) for v in centroid(t.mask)] if t.visible else None,
                "patches": int(t.mask.sum()),
                "bearing": [round(v, 1) for v in t.bearing] if t.bearing is not None else None,
            }
        if self.gated and state.steps % self.period_steps == 0:
            row["qwen"] = {
                "point": [round(v, 1) for v in state.seen_point] if state.seen_point else None,
                "box": [round(v, 1) for v in state.seen_box] if state.seen_box else None,
                "exit": state.exit_side,
                "valid": state.watch_valid,
                "note": state.memory,
                "search_side": state.search.side,
                "search_turned": round(state.search.turned, 1),
            }
        if self.cfg.instructions:
            row["instruction"] = state.instruction
        n = max(len(actions), 1)
        row["action"] = {
            "camera": [round(v, 2) for v in state.last_camera],
            **{k: round(sum(int(a.get(k, 0)) for a in actions) / n, 2)
               for k in ("attack", "forward", "inventory")},
        }  # fmt: skip
        row["ticks"] = [_tick_action(a) for a in actions]
        if choice is not None:
            row["policy"] = choice
        state.step_log.append(row)

    def _window_targets(self, state: _Slot) -> Targets:
        """The slot's targets over its context window, as a batch of one."""
        rows = state.target_history
        stacked = {k: torch.from_numpy(np.stack([r[k] for r in rows]))[None] for k in rows[0]}
        d = {k: v.to(self.device) for k, v in stacked.items()}  # each (1, S, K, ...)
        return Targets(
            kind=d["kind"].long(),
            mask=d["mask"],
            visible=d["visible"],
            has_bearing=d["has_bearing"],
            bearing=d["bearing"].float(),
            age=d["age"].float(),
            screen=d["screen"].float(),
        )

    def _decode(
        self, buttons: list[int], camera_out: torch.Tensor, generator: torch.Generator
    ) -> list[dict[str, Any]]:
        """One env action per tick from the button classes and the camera head's output."""
        head = self.cfg.camera_head
        t = self.camera_temperature
        if head == "joint":
            camera = self._sample(camera_out.float(), generator, t).tolist()
        elif head == "factorised":
            logits = camera_out.float()
            pitch = self._sample(logits[:, :N_BINS], generator, t).cpu().numpy()
            yaw = self._sample(logits[:, N_BINS:], generator, t).cpu().numpy()
            camera = self.tables.bins_to_joint[pitch, yaw].tolist()
        else:
            flow = self.policy.camera_head
            encoded = flow.sample(camera_out[None], temperature=t, generator=generator)  # pyright: ignore[reportCallIssue, reportAttributeAccessIssue]
            degrees = decode_degrees(encoded[0]).cpu().numpy()  # (ticks, 2)
            null = self.tables.null_joint
            out = []
            for tick, b in enumerate(buttons):
                action = self.codec.policy_to_env(int(b), null)
                if not self.tables.camera_off[int(b)]:
                    action["camera"] = degrees[tick].astype(np.float64)
                out.append(action)
            return out
        return [
            self.codec.policy_to_env(int(b), int(c)) for b, c in zip(buttons, camera, strict=True)
        ]

    @staticmethod
    def _sample(
        logits: torch.Tensor, generator: torch.Generator, temperature: float
    ) -> torch.Tensor:
        """Sample one class per row of ``(ticks, classes)`` logits (argmax at temperature 0)."""
        if temperature == 0:
            return logits.argmax(-1)
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    """``(rows,)`` entropy in nats of each row of ``(rows, classes)`` probabilities."""
    return -(probs * probs.clamp_min(1e-12).log()).sum(-1)


def _tick_action(action: dict[str, Any]) -> dict[str, Any]:
    """One tick's env action as logged: the keys held (value 1) and the camera in degrees."""
    out: dict[str, Any] = {k: int(v) for k, v in action.items() if k != "camera" and int(v)}
    camera = action.get("camera")
    if camera is not None:
        out["camera"] = [round(float(v), 2) for v in np.asarray(camera).reshape(-1)[:2]]
    return out


def _significant(value: Any, digits: int = 4) -> float:
    """``value`` as a float rounded to ``digits`` significant figures."""
    return float(f"{float(value):.{digits}g}")
