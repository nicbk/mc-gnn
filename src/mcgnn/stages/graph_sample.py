"""E5 stages 1-2, CPU half: a sample of training clips, with frames, labels and hindsight commands.

features/system2-graph/e5-design.md ("Staged generation"). Chooses clips from
the training split of the cached extractions by event group, then for each:

- decodes the frame at the start of every decision step with the extract
  stage's own decoder (``mcgnn.stages.extract._decode_clip``) and checks that
  its button, camera and menu labels equal the stored ones at every step, so
  frames and labels are aligned exactly as in training;
- takes the camera degrees from the labels stage;
- computes the hindsight commands at every System 2 tick
  (``mcgnn.graphs.commands.clip_commands``).

Writes into ``out_dir``:

- ``sample.npz``: ``frames`` ``(N, 360, 640, 3)`` uint8, one row per (clip,
  step), with ``clip_ids``, ``steps`` and ``gui_open`` ``(N,)`` (also the
  input of ``scripts/review_graphs.py``);
- ``sample.json``: per clip its id, source, event, task sentence, step
  count and the label commands per tick (none for simulator clips).

**Simulator clips** (user, 2026-10-13: stage 1's planned check that training
graphs match evaluation graphs): the first ``SIM_STEPS`` decision steps of a
few earlier evaluation rollouts (``SimVideo``), annotated exactly like the
recorded clips, so the two kinds of graph can be compared. Their first tick
is a real episode start. Rollouts record no menu state, so a menu counts as
open when the slot detector finds at least ``SIM_MENU_SLOTS`` slots (an open
inventory gives 43-48; world frames gave a few false ones at most): a proxy
for this check only, since the agent reads the simulator's ``isGuiOpen``.
They have no action labels, so they are left out of the tracking scores.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.graphs.annotate import task_sentence
from mcgnn.graphs.commands import clip_commands
from mcgnn.graphs.slots import detect

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt


@dataclass(frozen=True)
class Group:
    """Clips whose event key starts with ``prefix`` and is not in ``exclude``; ``count`` of them."""

    label: str
    prefix: str
    count: int
    exclude: tuple[str, ...] = ()

    def matches(self, event: str) -> bool:
        """Whether ``event`` belongs to the group."""
        return event.startswith(self.prefix) and event not in self.exclude


SMELTED = ("craft_item:cooked_beef", "craft_item:iron_ingot")
# Stage 1 (about 20 clips, every graph reviewed by hand): every kind of task the
# evaluation covers, sheep most.
STAGE1_GROUPS = (
    Group("sheep", "kill_entity:sheep", 4),
    Group("other kills", "kill_entity:", 3, ("kill_entity:sheep",)),
    Group("iron ore", "mine_block:iron_ore", 2),
    Group("obsidian", "mine_block:obsidian", 1),
    Group("other mining", "mine_block:", 2, ("mine_block:iron_ore", "mine_block:obsidian")),
    Group("crafting table", "craft_item:crafting_table", 2),
    Group("other crafting", "craft_item:", 4, ("craft_item:crafting_table", *SMELTED)),
    Group("smelting", "craft_item:cooked_beef", 1),
    Group("smelting", "craft_item:iron_ingot", 1),
)


@dataclass(frozen=True)
class SimVideo:
    """An evaluation rollout video: its path under the Volume root, and its task's event key."""

    path: str
    event: str


SIM_STEPS = 24  # decision steps per simulator clip: as long as a recorded clip (4.8 s)
SIM_MENU_SLOTS = 30
# Stage 1: two sheep rollouts of the latest E4 evaluation (T3+qwen, status.md 2026-10-12)
# and one crafting-table rollout of an earlier one. Only their frames are used.
STAGE1_SIM = (
    SimVideo(
        "results/2bf2f9dd47290b05de43705c7b9332c004cab80b6528d1deba799c64bf924fe1/videos/"
        "kill_entity-sheep-00.mp4",
        "kill_entity:sheep",
    ),
    SimVideo(
        "results/2bf2f9dd47290b05de43705c7b9332c004cab80b6528d1deba799c64bf924fe1/videos/"
        "kill_entity-sheep-02.mp4",
        "kill_entity:sheep",
    ),
    SimVideo(
        "results/5ca961a58911dcec90260ee8a3445b5cee50a05246326bdd45f600857580dfd8/videos/"
        "craft_item-crafting_table-00.mp4",
        "craft_item:crafting_table",
    ),
)


@dataclass(frozen=True)
class GraphSampleConfig:
    """Which clips to sample. ``period``: steps per System 2 tick (as ``TargetConfig``)."""

    groups: tuple[Group, ...] = STAGE1_GROUPS
    sim_videos: tuple[SimVideo, ...] = STAGE1_SIM
    seed: int = 0
    period: int = 5


@dataclass(frozen=True)
class ClipRef:
    """Where a clip's stored labels are: source index, shard, first row, step count."""

    clip_id: str
    event: str
    source: int
    shard: int
    start: int
    n_steps: int


def choose(candidates: list[ClipRef], groups: tuple[Group, ...], seed: int) -> list[ClipRef]:
    """``count`` clips per group, drawn without replacement in a fixed order (seeded).

    A clip is drawn at most once over all groups. A group with too few clips
    takes what there is.
    """
    rng = random.Random(seed)
    taken: set[str] = set()
    out: list[ClipRef] = []
    for group in groups:
        pool = sorted(
            (c for c in candidates if group.matches(c.event) and c.clip_id not in taken),
            key=lambda c: c.clip_id,
        )
        for c in rng.sample(pool, min(group.count, len(pool))):
            taken.add(c.clip_id)
            out.append(c)
    return out


def _candidates(extract_dirs: list[Path]) -> list[ClipRef]:
    """Every training-split clip of every shard of ``extract_dirs``."""
    out = []
    for source, extract_dir in enumerate(extract_dirs):
        for path in sorted((extract_dir / "shards").glob("shard-*.labels.npz")):
            shard = int(path.name.removeprefix("shard-").removesuffix(".labels.npz"))
            with np.load(path) as z:
                rows = zip(
                    z["clip_ids"], z["events"], z["is_val"], z["starts"], z["n_steps"], strict=True
                )
                out += [
                    ClipRef(str(c), str(e), source, shard, int(a), int(n))
                    for c, e, v, a, n in rows
                    if not bool(v)
                ]
    return out


def _video_steps(path: Path, ticks: int, n_steps: int) -> npt.NDArray[np.uint8]:
    """``(n, H, W, 3)`` uint8: the frames starting a rollout's first ``n_steps`` steps.

    Frame ``k`` of an evaluation video is the view after ``k`` ticks
    (``mcgnn.evaluation.worker``), so decision step ``s`` starts at frame
    ``s * ticks``. Fewer rows if the video is shorter.
    """
    import av

    wanted = {s * ticks for s in range(n_steps)}
    out = []
    with av.open(str(path)) as container:
        for k, frame in enumerate(container.decode(video=0)):
            if k in wanted:
                out.append(frame.to_ndarray(format="rgb24"))
            if k >= max(wanted):
                break
    if not out:
        raise ValueError(f"{path}: no frames")
    return np.stack(out)


def run(
    cfg: GraphSampleConfig,
    extract_dirs: list[Path],
    labels_dirs: list[Path],
    pack_dirs: list[Path],
    n_shards: list[int],
    n_packs: list[int],
    ticks: int,
    out_dir: Path,
    volume_root: Path | None = None,
) -> dict[str, Any]:
    """Sample, decode, check and store the clips (see the module docstring); return a summary.

    ``volume_root``: where ``cfg.sim_videos`` paths start; None skips them.
    """
    from mcgnn.stages.extract import _decode_clip, _init_decoder
    from mcgnn.stages.pack import read_index, read_pack

    started = time.time()
    _init_decoder()  # the action codec _decode_clip uses (set per worker in the extract stage)
    candidates = _candidates(extract_dirs)
    if not candidates:  # e.g. extract keys computed by different code point at no result
        raise FileNotFoundError(f"no training clips under {[str(d) for d in extract_dirs]}")
    chosen = choose(candidates, cfg.groups, cfg.seed)
    frames, row_clips, row_steps, row_gui = [], [], [], []
    clips_meta = []
    for ref in chosen:
        packs = range(ref.shard, n_packs[ref.source], n_shards[ref.source])
        pack_dir = pack_dirs[ref.source]
        pack = next(
            p for p in packs
            if any(str(e["row"]["clip_id"]) == ref.clip_id for e in read_index(pack_dir, p))
        )  # fmt: skip
        _, parquet, video = next(
            item for item in read_pack(pack_dir, pack)
            if str(item[0]["clip_id"]) == ref.clip_id
        )  # fmt: skip
        clip = _decode_clip(parquet, video, ticks)
        if clip is None:
            raise ValueError(f"{ref.clip_id}: frame and label counts differ")
        base = extract_dirs[ref.source] / "shards" / f"shard-{ref.shard:03d}"
        rows = slice(ref.start, ref.start + ref.n_steps)
        with np.load(str(base) + ".labels.npz") as z:
            stored = {k: z[k][rows] for k in ("buttons", "camera", "gui_open")}
        for k, v in stored.items():  # frames and labels aligned exactly as in training
            if not np.array_equal(np.asarray(clip[k]), v):
                raise ValueError(f"{ref.clip_id}: decoded {k} differ from the stored labels")
        degrees_path = labels_dirs[ref.source] / "shards" / f"shard-{ref.shard:03d}.camera_deg.npy"
        camera_deg = np.load(degrees_path, mmap_mode="r")[rows]
        hindsight = clip_commands(stored["buttons"], camera_deg, stored["gui_open"], cfg.period)
        frames.append(clip["frames"])
        row_clips += [ref.clip_id] * ref.n_steps
        row_steps += list(range(ref.n_steps))
        row_gui += [int(g) for g in stored["gui_open"]]
        clips_meta.append({
            "clip_id": ref.clip_id, "source": "recorded",
            "event": ref.event, "task": task_sentence(ref.event),
            "n_steps": ref.n_steps, "tick_steps": hindsight.steps,
            "hindsight": [[[c.head, list(c.directions), c.manner] for c in tick]
                          for tick in hindsight.ticks],
        })  # fmt: skip
    sims = cfg.sim_videos if volume_root is not None else ()
    for index, sim in enumerate(sims):
        assert volume_root is not None
        sim_frames = _video_steps(volume_root / sim.path, ticks, SIM_STEPS)
        clip_id = f"sim-{index}-{sim.event.replace(':', '-')}"
        menu = [len(detect(f)) >= SIM_MENU_SLOTS for f in sim_frames]
        frames.append(sim_frames)
        row_clips += [clip_id] * len(sim_frames)
        row_steps += list(range(len(sim_frames)))
        row_gui += [int(m) for m in menu]
        clips_meta.append({
            "clip_id": clip_id, "source": "simulator", "video": sim.path,
            "event": sim.event, "task": task_sentence(sim.event),
            "n_steps": len(sim_frames), "tick_steps": list(range(0, len(sim_frames), cfg.period)),
            "hindsight": None,
        })  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    # Built on local disk, then copied as one large file (Volume I/O rules).
    local = tempfile.mkdtemp()
    np.savez(
        f"{local}/sample.npz",
        frames=np.concatenate(frames),
        clip_ids=np.array(row_clips),
        steps=np.array(row_steps),
        gui_open=np.array(row_gui, dtype=np.uint8),
    )
    shutil.copyfile(f"{local}/sample.npz", out_dir / "sample.npz")
    (out_dir / "sample.json").write_text(json.dumps({"clips": clips_meta}, indent=1))
    groups: dict[str, int] = {}
    for group in cfg.groups:
        groups[group.label] = groups.get(group.label, 0) + sum(
            group.matches(c.event) for c in chosen
        )
    return {
        "n_clips": len(chosen),
        "n_sim_clips": len(sims),
        "n_frames": len(row_clips),
        "menu_frames": int(sum(row_gui)),
        "by_group": groups,
        "events": sorted({c.event for c in chosen}),
        "seconds": round(time.time() - started, 1),
    }
