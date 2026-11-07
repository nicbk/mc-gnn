"""Slot crops → frozen DINOv3 vectors, and the training table of decisions.

**A crop's vector** (``CropEncoder``): the 16×16 px crop (``layout.crops``),
upscaled ×7 by nearest neighbour to 112×112 (Minecraft icons are pixel art,
so the pixels stay sharp; 112 px = 7×7 DINO patches), normalised with the
checkpoint's statistics, through DINOv3 ViT-L/16 (``features.encoders.ENCODERS
["dinov3_vitl"]``, the project's pinned revision); the vector is the CLS
token's final state (1024 floats).

**Crops are de-duplicated** by their bytes before encoding (``build``); video
compression makes repeats differ slightly, so about one crop in three is new.

**The table** (``build``, written to ``out``):

- ``decisions.npz``: per decision ``episode``, ``recipe`` (index into
  ``recipes.all_recipes``), ``split`` (0 train, 1 val, 2 held out),
  ``source``, ``target`` (``parse``; ``STOP`` = -1), ``tick``, ``step`` (its
  order in the episode), and ``crop`` ``(D, N_NODES)`` int32 indices into the
  unique crops;
- ``crops.npy`` ``(U, 16, 16, 3)`` uint8, the unique crops;
- ``vectors.npy`` ``(U, 1024)`` float16 (``encode``);
- ``tasks.json``: each episode's own task text.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mcgnn.crafting.episodes import HELD, TRAIN, VAL, listed, split_of, uses_book
from mcgnn.crafting.frames import clean_crops, read_all
from mcgnn.crafting.layout import HELD_NODE, OUTPUT, ROLES
from mcgnn.crafting.parse import decisions
from mcgnn.crafting.recipes import all_recipes

UPSCALE = 7  # 16 px → 112 px
DIM = 1024
SPLITS = (TRAIN, VAL, HELD)


COUNT_BOX = (slice(8, 16), slice(9, 16))  # rows, columns of a crop where the stack size is drawn


def mask_count(crops: np.ndarray) -> np.ndarray:
    """A copy of ``(N, 16, 16, 3)`` crops with the stack-size digits' corner set to the slot grey.

    The digits moved DINO's vector more than some items differ (2026-11-06,
    ``items`` module docstring); the icon loses its bottom-right corner, the same
    for every crop.
    """
    out = np.array(crops, copy=True)
    out[:, COUNT_BOX[0], COUNT_BOX[1]] = 139
    return out


class CropEncoder:
    """Frozen DINOv3 ViT-L/16 over upscaled slot crops (module docstring)."""

    def __init__(self, device: str = "cpu", dtype: torch.dtype = torch.float32):
        """On a GPU use bfloat16.

        float16 overflows in DINOv3 ViT-L (every vector came out NaN,
        2026-11-06), as ``features.encoders.FrozenEncoder``'s default avoids.
        """
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel

        from mcgnn.features.encoders import ENCODERS

        spec = ENCODERS["dinov3_vitl"]
        self.device, self.dtype = device, dtype
        self.model = (
            AutoModel.from_pretrained(spec.hf_id, revision=spec.revision, dtype=dtype)
            .to(device)
            .eval()
        )
        # The processor's statistics, read from its config (the processor class itself needs
        # torchvision, which the laptop's environment does not have).
        config = json.loads(Path(hf_hub_download(spec.hf_id, "preprocessor_config.json",
                                                 revision=spec.revision)).read_text())  # fmt: skip
        self.mean = torch.tensor(config["image_mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(config["image_std"], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, crops: np.ndarray, batch: int = 256) -> np.ndarray:
        """``(N, 16, 16, 3)`` uint8 → ``(N, DIM)`` float32 CLS vectors of the count-masked crops."""
        crops = mask_count(crops)
        out = []
        for i in range(0, len(crops), batch):
            x = torch.from_numpy(crops[i : i + batch]).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            x = F.interpolate(x, scale_factor=UPSCALE, mode="nearest")
            x = ((x - self.mean) / self.std).to(self.dtype)
            out.append(self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
            if not np.isfinite(out[-1]).all():
                raise FloatingPointError(f"non-finite vectors in batch {i // batch} ({self.dtype})")
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)


def build(dataset: Path, out: Path, log=print) -> dict:
    """Parse every kept episode and store its decisions and de-duplicated clean crops (no encoding).

    A decision's crops (``frames``): each slot's first clean crop between the
    decision frame and its first click; the held node, the pick-up source's crop
    while a stack is held (``parse.Decision.holding``), else the canonical empty
    crop (the most common crop of the empty grid at episodes' first decisions,
    stored as ``empty_crop.npy`` for evaluation).
    """
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    recipe_index = {r: i for i, r in enumerate(all_recipes())}
    unique: dict[bytes, int] = {}
    crops_list: list[np.ndarray] = []
    rows: dict[str, list] = {k: [] for k in
                             ("episode", "recipe", "split", "source", "target",
                              "tick", "step")}  # fmt: skip
    crop_ids, tasks, dropped, first_grid = [], {}, 0, []

    def crop_id(crop: np.ndarray) -> int:
        key = crop.tobytes()
        if key not in unique:
            unique[key] = len(crops_list)
            crops_list.append(crop)
        return unique[key]

    episodes = listed(dataset / "meta" / "episodes.jsonl")
    for n, e in enumerate(episodes):
        df = pd.read_parquet(dataset.parent / e.parquet())
        actions = np.stack(df["action"])
        cursor = np.stack(df["observation.state"])[:, 2:4]
        if uses_book(actions, cursor):
            dropped += 1
            continue
        ds = decisions(actions, cursor)  # gate 1: raises on any episode it cannot explain
        frames = read_all(dataset.parent / e.video())
        tasks[e.index] = e.task
        held_id = -1
        for k, d in enumerate(ds):
            slots = [
                crop_id(c) for c in clean_crops(frames, cursor, d.tick, min(d.press, len(frames)))
            ]
            if k == 0:
                first_grid += slots[:9]
            crop_ids.append(slots + [held_id if d.holding else -1])
            if d.source >= 0 and d.source != HELD_NODE and ROLES[d.source] != OUTPUT:
                held_id = slots[d.source]  # a pick-up: the stack's crop as it lay in its slot
            for name, value in (("episode", e.index), ("recipe", recipe_index[e.recipe]),
                                ("split", SPLITS.index(split_of(e))), ("source", d.source),
                                ("target", d.target), ("tick", d.tick), ("step", k)):  # fmt: skip
                rows[name].append(value)
        if n % 500 == 0:
            log(f"{n}/{len(episodes)} episodes, {len(crops_list)} unique crops")
    crop = np.array(crop_ids, np.int32)
    empty_id = int(np.bincount(first_grid).argmax())
    crop[crop < 0] = empty_id  # nothing held: the empty-slot crop
    np.savez(
        out / "decisions.npz", crop=crop, **{k: np.array(v, np.int64) for k, v in rows.items()}
    )
    np.save(out / "crops.npy", np.stack(crops_list))
    np.save(out / "empty_crop.npy", crops_list[empty_id])
    (out / "tasks.json").write_text(json.dumps(tasks))
    summary = {"episodes": len(tasks), "dropped_book": dropped, "decisions": len(crop_ids),
               "unique_crops": len(crops_list), "empty_crop": empty_id}  # fmt: skip
    (out / "build.json").write_text(json.dumps(summary))
    return summary


def encode(out: Path, encoder: CropEncoder, log=print) -> None:
    """Encode ``crops.npy`` into ``vectors.npy`` (float16); resumes from a partial file."""
    crops = np.load(out / "crops.npy")
    path = out / "vectors.npy"
    done_path = out / "vectors.done"
    vec = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+",
                                    dtype=np.float16, shape=(len(crops), DIM))  # fmt: skip
    start = int(done_path.read_text()) if done_path.exists() else 0
    step = 2048
    for i in range(start, len(crops), step):
        vec[i : i + step] = encoder(crops[i : i + step]).astype(np.float16)
        vec.flush()
        done_path.write_text(str(min(i + step, len(crops))))
        log(f"encoded {min(i + step, len(crops))}/{len(crops)}")
