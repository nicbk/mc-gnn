"""How predictable are human camera actions at the granularity the policy predicts?

Validation clips only (gate split). On moved ticks (camera class != null):
- per-tick bin accuracy and MAE of simple predictors that use action history;
- how much of the motion is tick-to-tick timing within a 0.2 s step vs the step's total.
"""

import glob, sys
import numpy as np
import torch
from mcgnn.camera import CameraTables, degrees_to_bins

d = sys.argv[1]
t = CameraTables.build()
null = t.null_joint
clips = []  # (event, camera classes (S,4), degrees (S,4,2), gui (S,))
for f in sorted(glob.glob(f"{d}/shard-*.labels.npz")):
    z = np.load(f)
    deg = np.load(f.replace(".labels.npz", ".camera_deg.npy"))
    for cid, ev, v, s0, n in zip(
        z["clip_ids"], z["events"], z["is_val"], z["starts"], z["n_steps"]
    ):
        if v:
            clips.append(
                (
                    str(ev),
                    z["camera"][s0 : s0 + n].astype(np.int64),
                    deg[s0 : s0 + n].clip(-10, 10),
                    z["gui_open"][s0 : s0 + n],
                )
            )
print("val clips", len(clips))


def evaluate(name, select=lambda ev: True, gui=None):
    hits = {k: [] for k in ("prev_tick", "prev_step_last", "prev_step_mean", "majority")}
    err = {k: [] for k in hits}
    within, between = [], []
    stepsum_now, stepsum_prev = [], []
    moved_all = []
    for ev, cam, deg, g in clips:
        if not select(ev):
            continue
        flat_c, flat_d = cam.reshape(-1), deg.reshape(-1, 2)
        flat_g = np.repeat(g, 4)
        for i in range(4, len(flat_c)):  # skip the first step (no history)
            if flat_c[i] == null or (gui is not None and bool(flat_g[i]) != gui):
                continue
            s = i // 4
            preds = {
                "prev_tick": flat_d[i - 1],
                "prev_step_last": flat_d[s * 4 - 1],
                "prev_step_mean": deg[s - 1].mean(0),
                "majority": np.zeros(2),
            }
            for k, p in preds.items():
                b = degrees_to_bins(torch.tensor(p)[None]).numpy()[0]
                hits[k].append(t.bins_to_joint[b[0], b[1]] == flat_c[i])
                err[k].append(np.abs(p - flat_d[i]).mean())
        for s in range(1, len(cam)):
            if gui is not None and bool(g[s]) != gui:
                continue
            stepsum_now.append(deg[s].sum(0))
            stepsum_prev.append(deg[s - 1].sum(0))
            within.append(((deg[s] - deg[s].mean(0)) ** 2).sum())
            between.append((deg[s].mean(0) ** 2).sum() * 4)
    n = len(hits["majority"])
    if n == 0:
        return
    print(f"\n== {name}: {n} moved ticks")
    for k in hits:
        print(f"  {k:15s} bin acc {np.mean(hits[k]):.3f}   MAE {np.mean(err[k]):.2f} deg")
    a, b = np.array(stepsum_now), np.array(stepsum_prev)
    for ax, nm in ((0, "pitch"), (1, "yaw")):
        print(
            f"  step-total {nm} autocorrelation (this step vs previous): {np.corrcoef(a[:, ax], b[:, ax])[0, 1]:.2f}"
        )
    print(
        f"  share of motion energy that is tick-to-tick within a step: {np.sum(within) / (np.sum(within) + np.sum(between)):.2f}"
    )


evaluate("all validation clips")
evaluate("menus open (cursor)", gui=True)
evaluate("menus closed (camera)", gui=False)
evaluate("crafting_table clips", lambda ev: ev == "craft_item:crafting_table")
evaluate("sheep clips", lambda ev: ev == "kill_entity:sheep")
