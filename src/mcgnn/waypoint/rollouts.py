"""Record VPT's own play: frames, actions and positions, for hindsight waypoint labels.

One episode: a fresh plains world (``seed``), daylight held, VPT playing with
no goal for ``ticks`` steps at 20 Hz, 128 × 128 frames. The checkpoint is
``rl-from-foundation-2x`` (the one decided for the fine-tuning) unless another
of OpenAI's 2x weight files is named (``WEIGHTS``).

**Scripted turns** (``turns=True``): VPT walks where it faces and rarely turns,
so its future positions are almost always straight ahead and hindsight goals
never lie to the side or behind (measured 2026-11-05: 94–99% ahead within 5 s).
With turns on, every ``TURN_GAP`` ticks (random) the camera is turned by a
random angle (45–180°, either way) over ``ceil(angle / TURN_STEP)`` ticks, no
other key pressed; then VPT plays on. Those ticks' recorded actions are the
turn, in VPT's own indices (``env_action_to_agent_action``), and ``scripted``
marks them. VPT still sees every frame, so its memory stays consistent.

Saved per episode, ``<out>/seed<seed>.npz`` (compressed):

- ``frames``: ``(T, 128, 128, 3)`` uint8, what VPT saw before each action;
- ``buttons``, ``camera``: ``(T,)`` int64, VPT's action as its own indices
  (``pi_head``'s classes: the training labels);
- ``pos``: ``(T, 5)`` float64, ``x, y, z, yaw, pitch`` at each frame
  (``player_pos``; blocks and degrees);
- ``forward``, ``attack``, ``jump``: ``(T,)`` uint8, those keys in the action
  the simulator was given (for the sanity summary);
- ``scripted``: ``(T,)`` uint8, 1 where the action was a scripted turn.

Run under ``xvfb-run``:
``python -m mcgnn.waypoint.rollouts <out_dir> <seed> <ticks> [<cache> [<weights> [turns]]]``.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

MODELS_URL = "https://openaipublic.blob.core.windows.net/minecraft-rl/models/"
WEIGHTS = ("rl-from-foundation-2x", "foundation-model-2x", "rl-from-early-game-2x")
COMMANDS = ["/time set day", "/gamerule doDaylightCycle false"]
PRESSED = ("forward", "attack", "jump")  # keys read back from the simulator's action
TURN_GAP = (60, 140)  # ticks between scripted turns (3 to 7 seconds)
TURN_ANGLE = (45.0, 180.0)  # degrees, either direction
TURN_STEP = 9.0  # degrees per tick (VPT's camera action reaches 10)
ENV_KEYS = ("forward", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use",
            "drop", "inventory", *(f"hotbar.{i}" for i in range(1, 10)))  # fmt: skip


def turn_action(sim: Any, yaw_degrees: float) -> dict[str, Any]:
    """An agent-format action that only turns the camera by ``yaw_degrees`` this tick."""
    env: dict[str, Any] = {k: np.zeros(1) for k in ENV_KEYS}  # a batch of one, as required
    env["camera"] = np.array([[0.0, yaw_degrees]])
    agent = sim.env_action_to_agent_action(env)  # buttons, camera: (1, 1)
    return {k: v[0] for k, v in agent.items()}  # (1,), the shape VPT's own actions have


def fetch_vpt(cache: Path, weights: str = WEIGHTS[0]) -> tuple[Path, Path]:
    """VPT's 2x model file and a weights file, downloaded into ``cache`` once (atomic rename)."""
    if weights not in WEIGHTS:
        raise ValueError(f"unknown VPT weights {weights!r}")
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("2x.model", f"{weights}.weights"):
        path = cache / name
        if not path.exists():
            part = path.with_suffix(path.suffix + f".part{time.time_ns()}")
            urllib.request.urlretrieve(MODELS_URL + name, part)
            part.rename(path)
    return cache / "2x.model", cache / f"{weights}.weights"


def _pos(info: dict[str, Any]) -> list[float]:
    p = info["player_pos"]
    return [float(p["x"]), float(p["y"]), float(p["z"]), float(p["yaw"]), float(p["pitch"])]


def record(
    out: Path, seed: int, ticks: int, cache: Path, weights: str = WEIGHTS[0], turns: bool = False
) -> dict[str, Any]:
    """Play one episode and save it (module docstring); returns a summary."""
    import torch
    from minestudio.models.vpt.body import load_vpt_policy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import CommandsCallback

    began = time.time()
    model_path, weights_path = fetch_vpt(cache, weights)
    torch.set_num_threads(4)
    policy = load_vpt_policy(str(model_path), str(weights_path)).eval()
    sim = MinecraftSim(
        action_type="agent",
        obs_size=(128, 128),
        seed=seed,
        preferred_spawn_biome="plains",
        callbacks=[CommandsCallback(COMMANDS)],
    )
    obs, info = sim.reset()
    frames = np.zeros((ticks, 128, 128, 3), np.uint8)
    buttons, camera = np.zeros(ticks, np.int64), np.zeros(ticks, np.int64)
    pos = np.zeros((ticks, 5))
    keys = {k: np.zeros(ticks, np.uint8) for k in (*PRESSED, "scripted")}
    rng = np.random.default_rng([seed, 31])
    memory, next_turn, turning = None, int(rng.integers(*TURN_GAP)), []
    for t in range(ticks):
        frames[t] = obs["image"]
        pos[t] = _pos(info)
        action, memory = policy.get_action(obs, memory, input_shape="*")  # VPT sees every frame
        if turns and not turning and t >= next_turn:
            angle = float(rng.uniform(*TURN_ANGLE)) * float(rng.choice([-1.0, 1.0]))
            n = int(np.ceil(abs(angle) / TURN_STEP))
            turning = [angle / n] * n
            next_turn = t + n + int(rng.integers(*TURN_GAP))
        if turning:
            action = turn_action(sim, turning.pop())
            keys["scripted"][t] = 1
        buttons[t] = int(np.asarray(action["buttons"]).item())
        camera[t] = int(np.asarray(action["camera"]).item())
        obs, _, terminated, truncated, info = sim.step(action)
        for k in PRESSED:  # the simulator wrote the env-format keys into the action
            keys[k][t] = int(np.asarray(action.get(k, 0)).item())
        if terminated or truncated:
            frames, buttons, camera, pos = (
                frames[: t + 1],
                buttons[: t + 1],
                camera[: t + 1],
                pos[: t + 1],
            )
            keys = {k: v[: t + 1] for k, v in keys.items()}
            break
    sim.close()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"seed{seed}.npz", frames=frames, buttons=buttons, camera=camera, pos=pos, **keys
    )
    travelled = float(np.linalg.norm(np.diff(pos[:, [0, 2]], axis=0), axis=1).sum())
    return {
        "seed": seed,
        "weights": weights,
        "ticks": len(pos),
        "seconds": time.time() - began,
        "path_blocks": travelled,
        "net_blocks": float(np.linalg.norm(pos[-1, [0, 2]] - pos[0, [0, 2]])),
        "turns": turns,
        "scripted_share": float(keys["scripted"].mean()),
        "forward_share": float(keys["forward"].mean()),
        "attack_share": float(keys["attack"].mean()),
    }


if __name__ == "__main__":
    out_dir, seed_arg, ticks_arg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    cache_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("/tmp/vpt")
    weights_arg = sys.argv[5] if len(sys.argv) > 5 else WEIGHTS[0]
    turns_arg = len(sys.argv) > 6 and sys.argv[6] == "turns"
    summary = record(Path(out_dir), seed_arg, ticks_arg, cache_dir, weights_arg, turns_arg)
    print(json.dumps(summary))
