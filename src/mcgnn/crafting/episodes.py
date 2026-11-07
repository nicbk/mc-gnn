"""The dataset's episodes this experiment uses, and their split (C9, C10).

``mc_scripted_gui`` (GameWAM, Hugging Face ``Yunncheng/gamewam-minecraft``,
Apache-2.0): 100 episodes per recipe. Kept: the experiment's recipes
(``recipes.all_recipes``), hand-crafted episodes only (an episode that clicks
the recipe-book button is dropped; features/relational-crafting/index.md).

**Split** (``split_of``): a held-out recipe (``recipes.HELD_OUT``) is never
trained on; of the others, ``VAL_SHARE`` of each recipe's episodes (by a
hash of the episode index, so the split does not depend on order) are
validation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mcgnn.crafting.recipes import HELD_OUT, all_recipes

if TYPE_CHECKING:
    from pathlib import Path

REPO_ID = "Yunncheng/gamewam-minecraft"
ROOT = "mc_scripted_gui"
BOOK_BUTTON = (246, 139)  # the recipe-book button's centre (px)
VAL_SHARE = 0.1
TRAIN, VAL, HELD = "train", "val", "held_out"


@dataclass(frozen=True)
class Episode:
    """One dataset episode: its index, recipe and own task text."""

    index: int
    recipe: str  # e.g. "iron_pickaxe"
    task: str  # the episode's own task text (a paraphrase)

    def parquet(self) -> str:
        """The episode's parquet path in the dataset repository."""
        return f"{ROOT}/data/chunk-{self.index // 1000:03d}/episode_{self.index:06d}.parquet"

    def video(self) -> str:
        """The episode's video path in the dataset repository."""
        c = self.index // 1000
        return f"{ROOT}/videos/chunk-{c:03d}/observation.images/episode_{self.index:06d}.mp4"


def listed(meta_episodes: Path) -> list[Episode]:
    """The experiment's recipes' episodes, from ``meta/episodes.jsonl`` (book ones kept)."""
    wanted = set(all_recipes())
    out = []
    for line in meta_episodes.open():
        e = json.loads(line)
        recipe = e["event_key"].removeprefix("craft_item:")
        if recipe in wanted:
            out.append(Episode(int(e["episode_index"]), recipe, e["tasks"][0]))
    return out


def uses_book(actions: np.ndarray, cursor: np.ndarray) -> bool:
    """Whether any left click lands on the recipe-book button (``actions`` ``(T, 22)``)."""
    down = actions[:, 9] > 0.5
    starts = np.flatnonzero(np.r_[down[0], down[1:] & ~down[:-1]])
    near = np.abs(cursor[starts] - np.array(BOOK_BUTTON)).max(1) < 10
    return bool(near.any())


def split_of(e: Episode) -> str:
    """``HELD`` for held-out recipes, else ``VAL`` or ``TRAIN``.

    The split is by a hash of the episode index (``VAL_SHARE`` of them to val).
    """
    if e.recipe in HELD_OUT:
        return HELD
    return VAL if is_validation(e.index) else TRAIN


def is_validation(index: int) -> bool:
    """Whether episode ``index`` is a validation episode (a hash, so independent of order)."""
    return int(hashlib.sha256(str(index).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < VAL_SHARE


def fold_split(
    recipes: list[str], recipe: np.ndarray, episode: np.ndarray, fold: int
) -> np.ndarray:
    """``(D,)`` 0 train, 1 val, 2 held out, for decisions of ``recipe`` indices and ``episode`` ids.

    C15: fold ``fold``'s held-out recipes (``recipes.held_out``) are never trained on; of the
    others, the validation episodes are the same in every fold (``is_validation``).
    """
    from mcgnn.crafting.recipes import held_out

    held = np.isin(np.array(recipes)[recipe], held_out(fold))
    val = np.array([is_validation(int(e)) for e in episode])
    return np.where(held, 2, np.where(val, 1, 0))
