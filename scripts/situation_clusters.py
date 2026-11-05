"""Do VPT's hidden states fall into consistent situations? Bars fixed in advance.

    python scripts/situation_clusters.py

Data: the recorded episodes (``outputs/waypoint/rollouts-*``) and VPT's states
over them (``outputs/waypoint/latents-v1``, ``mcgnn.waypoint.latents``;
foundation-model-2x). Clusters are fitted on the episodes of **even** world
seeds and scored on those of **odd** seeds: worlds never seen in fitting.

Features compared, each standardised and reduced to 64 dimensions (PCA fitted
on the fitting half), then k-means with ``K`` clusters:

- ``hidden``: VPT's transformer output (its state given the frames so far);
- ``image``: VPT's image encoder alone (no memory);
- ``pixels``: the frame at 16 × 16 (the baseline that knows nothing).

Behaviour labels per tick, from the recording: attack, forward, jump, scripted
turn, moving (more than 1 block in the next 10 ticks), turning (more than 20°
in the next 10 ticks); combined into one label of up to 64 values.

**Pass bars** (written 2026-11-05 before any result was seen), all on the
held-out worlds, for ``hidden``:

- (a) normalised mutual information between cluster and behaviour label at
  least 1.3× that of ``pixels``;
- (b) at least 70% of clusters hold ticks from 5 or more held-out worlds;
- (c) the median run of one cluster lasts at least 10 ticks;
- (d) the next different cluster is predicted (from the fitting half's
  transition counts) at least 2× as often as by always guessing the most common.

Also writes ``outputs/waypoint/situations/sheet.png``: 8 held-out frames from
each ``hidden`` cluster, with its size and behaviour rates.
"""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("outputs/waypoint")
K, DIMS, RESTARTS, ITERATIONS = 32, 64, 3, 50
HORIZON = 10  # ticks ahead for "moving" and "turning"


def load() -> list[dict]:
    """Every episode with latents: its features, labels, frames and world seed."""
    episodes = []
    for latent_path in sorted((ROOT / "latents-v1").glob("*/seed*.npz")):
        data_set, seed = latent_path.parent.name, int(latent_path.stem[4:])
        with np.load(latent_path) as f:
            hidden, image = f["hidden"].astype(np.float32), f["image"].astype(np.float32)
        with np.load(ROOT / data_set / latent_path.name) as f:
            frames, pos = f["frames"], f["pos"]
            keys = {k: f[k].astype(bool) for k in ("forward", "attack", "jump")}
            scripted = f["scripted"].astype(bool) if "scripted" in f else np.zeros(len(pos), bool)
        t = len(pos)
        ahead = np.minimum(np.arange(t) + HORIZON, t - 1)
        moving = np.linalg.norm(pos[ahead][:, [0, 2]] - pos[:, [0, 2]], axis=1) > 1.0
        turning = np.abs((pos[ahead, 3] - pos[:, 3] + 180) % 360 - 180) > 20
        bits = [keys["attack"], keys["forward"], keys["jump"], scripted, moving, turning]
        label = sum(b.astype(int) << i for i, b in enumerate(bits))
        small = frames.reshape(t, 16, 8, 16, 8, 3).mean((2, 4)).reshape(t, -1).astype(np.float32)
        episodes.append({
            "name": f"{data_set}/seed{seed}", "seed": seed, "hidden": hidden, "image": image,
            "pixels": small, "label": label, "frames": frames,
            "rates": np.stack(bits, 1).astype(float),
        })  # fmt: skip
    return episodes


def reduce(train: np.ndarray, rng: np.random.Generator):
    """A standardise-then-PCA map fitted on ``train`` rows."""
    mean, std = train.mean(0), train.std(0) + 1e-6
    sample = train[rng.choice(len(train), min(20000, len(train)), replace=False)]
    _, _, vt = np.linalg.svd((sample - mean) / std, full_matrices=False)
    basis = vt[:DIMS].T
    return lambda x: ((x - mean) / std) @ basis


def kmeans(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``(K, DIMS)`` centres: k-means++ starts, Lloyd iterations, the best of ``RESTARTS``."""
    best, best_cost = None, np.inf
    for _ in range(RESTARTS):
        centres = [x[rng.integers(len(x))]]
        for _ in range(K - 1):  # k-means++: far points are likelier next centres
            d = np.min(((x[:, None] - np.array(centres)[None]) ** 2).sum(-1), 1)
            centres.append(x[rng.choice(len(x), p=d / d.sum())])
        c = np.array(centres)
        for _ in range(ITERATIONS):
            assign = nearest(x, c)
            c = np.array(
                [x[assign == k].mean(0) if (assign == k).any() else c[k] for k in range(K)]
            )
        cost = ((x - c[nearest(x, c)]) ** 2).sum()
        if cost < best_cost:
            best, best_cost = c, cost
    assert best is not None
    return best


def nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Each row's nearest centre."""
    d = (x**2).sum(1)[:, None] - 2 * x @ centres.T + (centres**2).sum(1)[None]
    return d.argmin(1)


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised mutual information, ``2 I(a; b) / (H(a) + H(b))``."""
    joint = Counter(zip(a.tolist(), b.tolist(), strict=True))
    n = len(a)
    pa, pb = Counter(a.tolist()), Counter(b.tolist())
    mi = sum(c / n * np.log(c * n / (pa[x] * pb[y])) for (x, y), c in joint.items())
    h = lambda p: -sum(c / n * np.log(c / n) for c in p.values())  # noqa: E731
    return float(2 * mi / (h(pa) + h(pb)))


def runs(assign: np.ndarray) -> list[tuple[int, int]]:
    """``(cluster, length)`` of each run of one cluster."""
    out, start = [], 0
    for t in range(1, len(assign) + 1):
        if t == len(assign) or assign[t] != assign[start]:
            out.append((int(assign[start]), t - start))
            start = t
    return out


def main() -> None:
    """Run the check (module docstring) and print the result against the bars."""
    rng = np.random.default_rng(0)
    episodes = load()
    fit = [e for e in episodes if e["seed"] % 2 == 0]
    held = [e for e in episodes if e["seed"] % 2 == 1]
    print(f"{len(fit)} fitting episodes, {len(held)} held-out episodes "
          f"({len({e['seed'] for e in held})} held-out worlds)")  # fmt: skip
    labels = np.concatenate([e["label"] for e in held])
    scores, held_assign = {}, {}
    for feature in ("hidden", "image", "pixels"):
        project = reduce(np.concatenate([e[feature] for e in fit]), rng)
        centres = kmeans(project(np.concatenate([e[feature] for e in fit])), rng)
        per_episode = [nearest(project(e[feature]), centres) for e in held]
        fit_assign = [nearest(project(e[feature]), centres) for e in fit]
        held_assign[feature] = per_episode
        assign = np.concatenate(per_episode)
        worlds = [len({e["seed"] for e, a in zip(held, per_episode, strict=True) if (a == k).any()})
                  for k in range(K)]  # fmt: skip
        dwell = np.median([n for a in per_episode for _, n in runs(a)])
        moves: Counter = Counter()
        for a in fit_assign:
            seq = [c for c, _ in runs(a)]
            moves.update(itertools.pairwise(seq))
        table = np.zeros((K, K))
        for (i, j), c in moves.items():
            table[i, j] += c
        common = Counter(j for (_, j), c in moves.items() for _ in range(c)).most_common(1)[0][0]
        hit = base = total = 0
        for a in per_episode:
            seq = [c for c, _ in runs(a)]
            for i, j in itertools.pairwise(seq):
                total += 1
                hit += int(table[i].argmax() == j and table[i].sum() > 0)
                base += int(common == j)
        scores[feature] = {
            "nmi": nmi(assign, labels),
            "worlds_share": float(np.mean(np.array(worlds) >= 5)),
            "median_dwell": float(dwell),
            "next_accuracy": hit / max(total, 1),
            "next_baseline": base / max(total, 1),
        }
        s = scores[feature]
        print(f"{feature:7s} NMI {s['nmi']:.3f}  clusters in >=5 worlds {s['worlds_share']:.2f}  "
              f"median run {s['median_dwell']:.0f} ticks  next-cluster {s['next_accuracy']:.2f} "
              f"(always-most-common {s['next_baseline']:.2f})")  # fmt: skip
    h, p = scores["hidden"], scores["pixels"]
    bars = {
        "(a) NMI >= 1.3x pixels": h["nmi"] >= 1.3 * p["nmi"],
        "(b) >=70% of clusters in >=5 worlds": h["worlds_share"] >= 0.7,
        "(c) median run >= 10 ticks": h["median_dwell"] >= 10,
        "(d) next cluster >= 2x baseline": h["next_accuracy"] >= 2 * h["next_baseline"],
    }
    for name, ok in bars.items():
        print(("PASS " if ok else "FAIL ") + name)
    sheet(held, held_assign["hidden"], rng)


def sheet(held: list[dict], assign: list[np.ndarray], rng: np.random.Generator) -> None:
    """8 random held-out frames per cluster, with the cluster's size and behaviour rates."""
    size, per, label_w = 64, 8, 230
    frames = np.concatenate([e["frames"] for e in held])
    rates = np.concatenate([e["rates"] for e in held])
    a = np.concatenate(assign)
    image = Image.new("RGB", (label_w + per * size, K * size), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    for k in range(K):
        members = np.flatnonzero(a == k)
        r = rates[members].mean(0) if members.size else np.zeros(6)
        text = (f"cluster {k}: {members.size / len(a):.1%} of ticks\n"
                f"attack {r[0]:.0%} fwd {r[1]:.0%} jump {r[2]:.0%}\n"
                f"moving {r[4]:.0%} turning {r[5]:.0%} scripted {r[3]:.0%}")  # fmt: skip
        draw.text((4, k * size + 4), text, fill=(255, 255, 255))
        for i, t in enumerate(rng.choice(members, min(per, members.size), replace=False)):
            tile = Image.fromarray(frames[t]).resize((size, size))
            image.paste(tile, (label_w + i * size, k * size))
    out = ROOT / "situations"
    out.mkdir(parents=True, exist_ok=True)
    image.save(out / "sheet.png")
    print("wrote", out / "sheet.png")


if __name__ == "__main__":
    main()
