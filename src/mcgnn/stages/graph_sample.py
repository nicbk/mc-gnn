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

- ``clips/<clip_id>.npz`` (compressed), one per clip: ``frames``
  ``(n_steps, 360, 640, 3)`` uint8, the frame starting each decision step,
  and ``gui_open`` ``(n_steps,)`` uint8. One file per clip, so neither this
  stage nor the annotation holds a large sample in memory (stage 2: about
  400 clips, 6.6 GB of raw frames);
- ``sample.json``: per clip its id, source, event, task sentence, step
  count and the label commands per tick (none for simulator clips).

**Stage 2** (e5-plan.md) draws about 400 clips (``STAGE2_GROUPS``) from the
clips stage 1 did not use (``holdout``), so the prompts tuned on stage 1's
clips are checked on others, and 12 rollouts from other runs.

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
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.graphs.annotate import task_sentence
from mcgnn.graphs.commands import clip_commands
from mcgnn.graphs.slots import detect

if TYPE_CHECKING:
    from collections.abc import Callable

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


# Stage 2 (about 400 clips, checked by statistics against fixed levels and 30 random
# graphs reviewed): stage 1's mix, 20 times larger, without stage 1's clips (agent's
# choice, awaiting review).
STAGE2_GROUPS = (
    Group("sheep", "kill_entity:sheep", 60),
    Group("other kills", "kill_entity:", 60, ("kill_entity:sheep",)),
    Group("iron ore", "mine_block:iron_ore", 40),
    Group("obsidian", "mine_block:obsidian", 20),
    Group("other mining", "mine_block:", 60, ("mine_block:iron_ore", "mine_block:obsidian")),
    Group("crafting table", "craft_item:crafting_table", 40),
    Group("other crafting", "craft_item:", 80, ("craft_item:crafting_table", *SMELTED)),
    Group("smelting", "craft_item:cooked_beef", 20),
    Group("smelting", "craft_item:iron_ingot", 20),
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


def _rollouts(key: str, names: tuple[str, ...]) -> tuple[SimVideo, ...]:
    """Rollout videos ``names`` (e.g. ``"kill_entity-sheep-00"``) of evaluation result ``key``."""
    return tuple(
        SimVideo(f"results/{key}/videos/{n}.mp4", ":".join(n.split("-")[:2])) for n in names
    )


_SIX = tuple(
    f"{task}-{k:02d}"
    for task in ("kill_entity-sheep", "craft_item-crafting_table")
    for k in range(3)
)
# Stage 2: 6 sheep and 6 crafting-table rollouts from two evaluation runs stage 1 did not
# use (the volume holds rollouts of these two tasks only).
STAGE2_SIM = _rollouts(
    "c7f5953b37f54e517c8a362fccffec2610cd5a2beba24983767d356d2aaadc8e", _SIX
) + _rollouts("f69652ff5a030bb09b7592b6d072b446f4ec53e3f8464846fb1c177374072657", _SIX)


@dataclass(frozen=True)
class GraphSampleConfig:
    """Which clips to sample. ``period``: steps per System 2 tick (as ``TargetConfig``).

    ``holdout``: groups whose clips, drawn with the same seed, are left out
    (stage 2 leaves out stage 1's clips).
    """

    groups: tuple[Group, ...] = STAGE1_GROUPS
    sim_videos: tuple[SimVideo, ...] = STAGE1_SIM
    seed: int = 0
    period: int = 5
    holdout: tuple[Group, ...] = ()


STAGES = {
    1: GraphSampleConfig(),
    2: GraphSampleConfig(groups=STAGE2_GROUPS, sim_videos=STAGE2_SIM, holdout=STAGE1_GROUPS),
}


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


def _candidates(extract_dirs: list[Path], validation: bool = False) -> list[ClipRef]:
    """Every training-split clip of every shard of ``extract_dirs`` (with ``validation``, all)."""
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
                    if validation or not bool(v)
                ]
    return out


def _clip_meta(
    ref: ClipRef, extract_dirs: list[Path], labels_dirs: list[Path], period: int
) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
    """A recorded clip's ``sample.json`` entry, from its stored labels (no video needed).

    Returns the entry and the stored per-step ``buttons``, ``camera`` and
    ``gui_open`` the decoded clip must match.
    """
    base = extract_dirs[ref.source] / "shards" / f"shard-{ref.shard:03d}"
    rows = slice(ref.start, ref.start + ref.n_steps)
    with np.load(str(base) + ".labels.npz") as z:
        stored = {k: z[k][rows] for k in ("buttons", "camera", "gui_open")}
    degrees_path = labels_dirs[ref.source] / "shards" / f"shard-{ref.shard:03d}.camera_deg.npy"
    camera_deg = np.load(degrees_path, mmap_mode="r")[rows]
    hindsight = clip_commands(stored["buttons"], camera_deg, stored["gui_open"], period)
    meta = {
        "clip_id": ref.clip_id, "source": "recorded",
        "event": ref.event, "task": task_sentence(ref.event),
        "n_steps": ref.n_steps, "tick_steps": hindsight.steps,
        "hindsight": [[[c.head, list(c.directions), c.manner] for c in tick]
                      for tick in hindsight.ticks],
    }  # fmt: skip
    return meta, stored


def _sample_clip(
    ref: ClipRef,
    parquet: Any,
    video: Any,
    extract_dirs: list[Path],
    labels_dirs: list[Path],
    ticks: int,
    period: int,
) -> tuple[dict[str, Any], npt.NDArray[np.uint8], list[int]]:
    """Decode one recorded clip, check it against its stored labels, and describe it.

    Returns ``(meta, frames, gui_open)``: the clip's ``sample.json`` entry,
    its ``(n_steps, H, W, 3)`` uint8 frames (one per decision step) and its
    per-step menu flags. Raises if frames and labels disagree in any way.
    """
    from mcgnn.stages.extract import _decode_clip

    meta, stored = _clip_meta(ref, extract_dirs, labels_dirs, period)
    clip = _decode_clip(parquet, video, ticks)
    if clip is None:
        raise ValueError(f"{ref.clip_id}: frame and label counts differ")
    for k, v in stored.items():  # frames and labels aligned exactly as in training
        if not np.array_equal(np.asarray(clip[k]), v):
            raise ValueError(f"{ref.clip_id}: decoded {k} differ from the stored labels")
    gui = [int(g) for g in stored["gui_open"]]
    return meta, np.asarray(clip["frames"]), gui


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
    from mcgnn.stages.extract import _init_decoder
    from mcgnn.stages.pack import read_index, read_pack

    started = time.time()
    _init_decoder()  # the action codec _decode_clip uses (set per worker in the extract stage)
    candidates = _candidates(extract_dirs)
    if not candidates:  # e.g. extract keys computed by different code point at no result
        raise FileNotFoundError(f"no training clips under {[str(d) for d in extract_dirs]}")
    held = {c.clip_id for c in choose(candidates, cfg.holdout, cfg.seed)}
    chosen = choose([c for c in candidates if c.clip_id not in held], cfg.groups, cfg.seed)
    # Built on local disk, then copied clip by clip (Volume I/O rules).
    local = Path(tempfile.mkdtemp())
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    n_frames, menu_frames = 0, 0

    def store(clip_id: str, clip_frames: npt.NDArray[np.uint8], gui: list[int]) -> None:
        nonlocal n_frames, menu_frames
        np.savez_compressed(
            local / f"{clip_id}.npz", frames=clip_frames, gui_open=np.array(gui, dtype=np.uint8)
        )
        shutil.copyfile(local / f"{clip_id}.npz", out_dir / "clips" / f"{clip_id}.npz")
        (local / f"{clip_id}.npz").unlink()
        n_frames += len(clip_frames)
        menu_frames += int(sum(gui))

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
        meta, clip_frames, gui = _sample_clip(
            ref, parquet, video, extract_dirs, labels_dirs, ticks, cfg.period
        )
        store(ref.clip_id, clip_frames, gui)
        clips_meta.append(meta)
    sims = cfg.sim_videos if volume_root is not None else ()
    for index, sim in enumerate(sims):
        assert volume_root is not None
        sim_frames = _video_steps(volume_root / sim.path, ticks, SIM_STEPS)
        clip_id = f"sim-{index}-{sim.event.replace(':', '-')}"
        menu = [len(detect(f)) >= SIM_MENU_SLOTS for f in sim_frames]
        store(clip_id, sim_frames, [int(m) for m in menu])
        clips_meta.append({
            "clip_id": clip_id, "source": "simulator", "video": sim.path,
            "event": sim.event, "task": task_sentence(sim.event),
            "n_steps": len(sim_frames), "tick_steps": list(range(0, len(sim_frames), cfg.period)),
            "hindsight": None,
        })  # fmt: skip
    (out_dir / "sample.json").write_text(json.dumps({"clips": clips_meta}, indent=1))
    groups: dict[str, int] = {}
    for group in cfg.groups:
        groups[group.label] = groups.get(group.label, 0) + sum(
            group.matches(c.event) for c in chosen
        )
    return {
        "n_clips": len(chosen),
        "n_sim_clips": len(sims),
        "n_frames": n_frames,
        "menu_frames": menu_frames,
        "by_group": groups,
        "events": sorted({c.event for c in chosen}),
        "seconds": round(time.time() - started, 1),
    }


def run_full_part(
    extract_dirs: list[Path],
    labels_dirs: list[Path],
    pack_dirs: list[Path],
    n_shards: list[int],
    n_packs: list[int],
    ticks: int,
    period: int,
    out_dir: Path,
    part: int,
    n_parts: int,
    commit: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Stage 3's sample, part ``part`` of ``n_parts``: every clip of the packs it is given.

    Stage 3 annotates every clip, training and validation (user, 2026-10-14),
    so instead of choosing clips this reads each pack once and keeps every
    clip in it. The packs of all sources are listed in order and part ``k``
    takes every ``n_parts``-th, so parts can run in parallel on separate
    containers. A pack's clips are in extract shard ``pack % n_shards``
    (the pack stage deals packs to shards that way). Each clip is decoded and
    checked against its stored labels as in ``run`` (``_sample_clip``).

    Resumable: a clip whose file exists is not decoded again (its entry is
    rebuilt from the labels, which needs no video). Writes the clips into
    ``out_dir/clips`` and this part's entries to ``out_dir/parts/part-<k>.json``;
    ``merge_parts`` then writes ``sample.json``.
    """
    from mcgnn.stages.extract import _init_decoder
    from mcgnn.stages.pack import read_pack

    started = time.time()
    _init_decoder()
    refs = {c.clip_id: c for c in _candidates(extract_dirs, validation=True)}
    is_val = _validation_flags(extract_dirs)
    packs = [(s, p) for s in range(len(pack_dirs)) for p in range(n_packs[s])][part::n_parts]
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    (out_dir / "parts").mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp())
    entries, n_frames, menu_frames, reused, last_commit = [], 0, 0, 0, time.time()
    for source, pack in packs:
        for item, parquet, video in read_pack(pack_dirs[source], pack):
            clip_id = str(item["clip_id"])
            ref = refs.get(clip_id)
            if ref is None or ref.source != source or ref.shard != pack % n_shards[source]:
                raise ValueError(f"{clip_id} of pack {source}/{pack} is not in its extract shard")
            target = out_dir / "clips" / f"{clip_id}.npz"
            if target.exists():  # stored by an earlier attempt: describe it, do not decode
                meta, stored = _clip_meta(ref, extract_dirs, labels_dirs, period)
                gui = [int(g) for g in stored["gui_open"]]
                reused += 1
            else:
                meta, frames, gui = _sample_clip(
                    ref, parquet, video, extract_dirs, labels_dirs, ticks, period
                )
                np.savez_compressed(
                    local / target.name, frames=frames, gui_open=np.array(gui, dtype=np.uint8)
                )
                shutil.copyfile(local / target.name, target)
                (local / target.name).unlink()
            entries.append({**meta, "is_validation": is_val[clip_id]})
            n_frames += ref.n_steps
            menu_frames += int(sum(gui))
            if time.time() - last_commit > 60:
                commit()
                last_commit = time.time()
    (out_dir / "parts" / f"part-{part:03d}.json").write_text(json.dumps(entries))
    commit()
    return {
        "part": part, "n_parts": n_parts, "packs": len(packs), "n_clips": len(entries),
        "n_validation": sum(e["is_validation"] for e in entries), "n_frames": n_frames,
        "menu_frames": menu_frames, "reused": reused, "seconds": round(time.time() - started, 1),
    }  # fmt: skip


def _validation_flags(extract_dirs: list[Path]) -> dict[str, bool]:
    """Every clip's split as the extract stage stored it (by player, ``gamewam.is_validation``)."""
    flags: dict[str, bool] = {}
    for extract_dir in extract_dirs:
        for path in sorted((extract_dir / "shards").glob("shard-*.labels.npz")):
            with np.load(path) as z:
                flags.update(
                    {str(c): bool(v) for c, v in zip(z["clip_ids"], z["is_val"], strict=True)}
                )
    return flags


def merge_parts(out_dir: Path, n_parts: int) -> dict[str, Any]:
    """Join the parts' entries into ``sample.json`` (clips sorted by id); a summary.

    Raises:
        FileNotFoundError: a part is missing (it has not finished).
        ValueError: a clip appears in two parts.
    """
    entries: list[dict[str, Any]] = []
    for part in range(n_parts):
        entries += json.loads((out_dir / "parts" / f"part-{part:03d}.json").read_text())
    ids = [e["clip_id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("a clip is in two parts")
    entries.sort(key=lambda e: e["clip_id"])
    (out_dir / "sample.json").write_text(json.dumps({"clips": entries}, indent=1))
    return {
        "n_clips": len(entries),
        "n_validation": sum(e["is_validation"] for e in entries),
        "n_steps": sum(e["n_steps"] for e in entries),
        "ticks": sum(len(e["tick_steps"]) for e in entries),
    }
