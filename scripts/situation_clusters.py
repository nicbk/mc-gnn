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

import numpy as np
from PIL import Image, ImageDraw

from mcgnn.situations.cluster import ROOT, load, nearest, nmi, runs
from mcgnn.situations.cluster import kmeans as _kmeans
from mcgnn.situations.cluster import reduce as _reduce

K, DIMS, RESTARTS, ITERATIONS = 32, 64, 3, 50


def reduce(train, rng):
    """The shared standardise-then-PCA map, to ``DIMS`` dimensions."""
    return _reduce(train, rng, DIMS)


def kmeans(x, rng):
    """The shared k-means with this check's ``K``, ``RESTARTS`` and ``ITERATIONS``."""
    return _kmeans(x, K, rng, RESTARTS, ITERATIONS)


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
