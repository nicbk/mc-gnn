"""GameWAM ``vpt_event`` clips: event index, selection, split and download.

GameWAM re-packages the OpenAI VPT contractor data as 96-frame clips (4.8 s at
20 Hz) ending near a game event, in LeRobot v2.1 format: one parquet file
(actions, state) and one H.264 MP4 per clip. Each clip records the event key
and the contractor recording it came from (``raw_file_name``).
See research/datasets/training-data.md.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPO_ID = "Yunncheng/gamewam-minecraft"
SPLITS: tuple[str, ...] = ("6xx", "7xx", "8xx", "9xx", "10xx")
CHUNK_SIZE = 1000  # episodes per chunk directory (meta/info.json: chunks_size)
VIDEO_KEY = "observation.images"

# The nine benchmark events (research/benchmarks/task-suite.md).
TARGET_EVENTS: tuple[str, ...] = (
    "mine_block:iron_ore", "mine_block:obsidian",
    "kill_entity:sheep", "kill_entity:spider",
    "craft_item:crafting_table", "craft_item:diamond_sword", "craft_item:ladder",
    "craft_item:cooked_beef", "craft_item:iron_ingot",
)
# Families trained on, so skills transfer across related events.
EVENT_FAMILIES: tuple[str, ...] = ("craft_item:", "mine_block:", "kill_entity:")


@dataclass(frozen=True)
class Clip:
    """One GameWAM clip: where its files are and what event it ends at."""

    split: str
    episode_index: int
    event_key: str
    raw_file_name: str
    length: int

    @property
    def clip_id(self) -> str:
        """Unique, filesystem-safe identifier, e.g. ``7xx-000123``."""
        return f"{self.split}-{self.episode_index:06d}"

    @property
    def parquet_path(self) -> str:
        """Path of the clip's parquet file within the dataset repository."""
        chunk = self.episode_index // CHUNK_SIZE
        return f"vpt_event/{self.split}/data/chunk-{chunk:03d}/episode_{self.episode_index:06d}.parquet"

    @property
    def video_path(self) -> str:
        """Path of the clip's MP4 file within the dataset repository."""
        chunk = self.episode_index // CHUNK_SIZE
        return (f"vpt_event/{self.split}/videos/chunk-{chunk:03d}/{VIDEO_KEY}/"
                f"episode_{self.episode_index:06d}.mp4")


def load_index(split: str, cache_dir: Path, revision: str) -> list[Clip]:
    """Read one split's ``meta/episodes.jsonl`` at ``revision`` (cached in ``cache_dir``)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        REPO_ID,
        f"vpt_event/{split}/meta/episodes.jsonl",
        repo_type="dataset",
        revision=revision,
        cache_dir=str(cache_dir),
    )
    clips = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        clips.append(Clip(split=split, episode_index=int(row["episode_index"]),
                          event_key=str(row["event_key"]), raw_file_name=str(row["raw_file_name"]),
                          length=int(row["length"])))
    return clips


def select_clips(index: Iterable[Clip], n_family_extra: int, seed: int) -> list[Clip]:
    """All clips of the target events, plus a random sample of other family clips."""
    clips = list(index)
    targets = [c for c in clips if c.event_key in TARGET_EVENTS]
    others = [c for c in clips
              if c.event_key not in TARGET_EVENTS and c.event_key.startswith(EVENT_FAMILIES)]
    rng = random.Random(seed)
    extra = rng.sample(others, min(n_family_extra, len(others)))
    return sorted(targets + extra, key=lambda c: c.clip_id)


# raw_file_name: "data_<release>_<player alias>-<12 hex>-<YYYYMMDD>-<HHMMSS>", e.g.
# "data_10.0_gimpy-jade-panda-f153ac423f61-20220416-133812". One file is a few
# minutes of a longer play session. The 12-hex field is not a person: in the
# 10.0 release one value is shared by 378 aliases.
_RAW_NAME = re.compile(r"^data_[\d.]+_(?P<player>.+)-[0-9a-f]{12}-\d{8}-\d{6}$")


def player_of(clip: Clip) -> str:
    """The player alias a clip was recorded by, e.g. ``gimpy-jade-panda``."""
    match = _RAW_NAME.match(clip.raw_file_name)
    if match is None:
        raise ValueError(f"unrecognised raw_file_name: {clip.raw_file_name!r}")
    return match.group("player")


def is_validation(clip: Clip, val_fraction: float) -> bool:
    """Deterministic split by player, so no player is on both sides.

    Splitting by file would put neighbouring minutes of the same session (same
    world, base and inventory) on both sides: 68% of validation clips did so.
    The largest player holds 5.4% of the selected clips.
    """
    digest = hashlib.sha256(player_of(clip).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < val_fraction
