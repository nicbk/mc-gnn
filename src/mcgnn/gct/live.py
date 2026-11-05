"""The memory policy in the online evaluation: ``MemoryAgent``, in place of ``evaluation.Agent``.

The evaluation stage (``mcgnn.stages.evaluate``) runs unchanged: the same
tasks, worlds, seeds, trial budget and success rule as every other policy in
this project. ``gct.evaluate_main`` hands it this class, which has the
interface the stage uses (``start``, ``act``, ``slots``, ``pointer_calls``,
``pointer_seconds``).

Each 5 Hz step, for every slot at once: the frame is encoded exactly as the
training tokens were (``features.grid.grid_tokens``, the int8 round trip, the
dataset's projection, the int8 round trip again), the policy steps once with
that slot's own memory history, and one action per tick is sampled
(buttons at ``temperature``, the camera class at ``camera_temperature``),
decoded with the simulator's own codec as ``evaluation.Agent`` decodes the
joint camera head.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mcgnn.gct.policy import HISTORY, MemoryPolicy, PolicyConfig

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class _Slot:
    event_key: str
    goal: torch.Tensor  # (1024,)
    generator: torch.Generator
    history: torch.Tensor  # (25, memory_dim), newest first
    filled: torch.Tensor  # (25,) bool
    steps: int = 0
    step_log: list[dict[str, Any]] = field(default_factory=list)
    instruction_log: list[Any] = field(default_factory=list)


class MemoryAgent:
    """Serve actions for several concurrent episodes from one memory-policy checkpoint."""

    def __init__(
        self,
        policy_path: Path,
        encoder_name: str,
        device: torch.device,
        temperature: float,
        camera_temperature: float | None = None,
        **_unused: Any,
    ):
        """Load the checkpoint written by ``modal_gct.train``; other Agent options are ignored."""
        from mcgnn.actions import VPTActionCodec
        from mcgnn.features.encoders import FrozenEncoder

        ck = torch.load(policy_path, map_location=device, weights_only=False)
        if ck.get("kind") != "gct_memory":
            raise ValueError(f"{policy_path} is not a memory-policy checkpoint")
        self.device = device
        self.policy = MemoryPolicy(PolicyConfig(**ck["config"])).to(device).eval()
        self.policy.load_state_dict(ck["policy"])
        self.mean = torch.as_tensor(ck["pca"]["mean"], device=device)
        self.basis = torch.as_tensor(ck["pca"]["basis"], device=device)
        self.goals = {
            str(e): torch.as_tensor(v, device=device)
            for e, v in zip(ck["goals"]["events"], ck["goals"]["vectors"], strict=False)
        }
        self.encoder = FrozenEncoder(encoder_name, device)
        self.codec = VPTActionCodec()
        self.temperature = temperature
        self.camera_temperature = temperature if camera_temperature is None else camera_temperature
        self.slots: dict[int, _Slot] = {}
        self.pointer_calls, self.pointer_seconds = 0, 0.0  # no System 2

    def start(self, slot: int, event_key: str, sampling_seed: int) -> None:
        """Begin a new episode in ``slot`` for task ``event_key`` (a goal seen in training)."""
        if event_key not in self.goals:
            raise KeyError(f"task {event_key!r} was not a training goal: {sorted(self.goals)}")
        m = self.policy.cfg.memory_dim
        self.slots[slot] = _Slot(
            event_key,
            self.goals[event_key],
            torch.Generator(device=self.device).manual_seed(sampling_seed),
            torch.zeros(HISTORY, m, device=self.device),
            torch.zeros(HISTORY, dtype=torch.bool, device=self.device),
        )

    def tokens(self, frames: np.ndarray) -> torch.Tensor:
        """``(N, 360, 640, 3)`` uint8 → ``(N, 145, 256)``: exactly the training tokens' path."""
        from mcgnn.features.grid import grid_tokens
        from mcgnn.features.quantize import roundtrip

        raw = roundtrip(grid_tokens(self.encoder, frames))
        return roundtrip((raw - self.mean) @ self.basis)

    @torch.inference_mode()
    def act(
        self, frames: dict[int, np.ndarray], menus: dict[int, bool] | None = None
    ) -> dict[int, list[dict[str, Any]]]:
        """Next 4 env actions for each slot (``menus`` is unused: no System 2)."""
        slots = sorted(frames)
        vision = self.tokens(np.stack([frames[s] for s in slots]))
        states = [self.slots[s] for s in slots]
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            logits_b, logits_c, memory = self.policy.step(
                vision,
                torch.stack([st.goal for st in states]),
                torch.stack([st.history for st in states]),
                torch.stack([st.filled for st in states]),
            )
        actions: dict[int, list[dict[str, Any]]] = {}
        for i, (slot, st) in enumerate(zip(slots, states, strict=False)):
            buttons = _sample(logits_b[i].float(), st.generator, self.temperature)
            camera = _sample(logits_c[i].float(), st.generator, self.camera_temperature)
            actions[slot] = [
                self.codec.policy_to_env(int(b), int(c))
                for b, c in zip(buttons.tolist(), camera.tolist(), strict=False)
            ]
            st.history = torch.cat([memory[i : i + 1].float(), st.history[:-1]])
            st.filled = torch.cat([st.filled.new_ones(1), st.filled[:-1]])
            st.step_log.append(
                {"step": st.steps, "buttons": buttons.tolist(), "camera": camera.tolist()}
            )
            st.steps += 1
        return actions


def _sample(logits: torch.Tensor, generator: torch.Generator, temperature: float) -> torch.Tensor:
    """One class per row of ``(ticks, classes)`` logits (argmax at temperature 0)."""
    if temperature == 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
