"""Grounded targets: tracker, hindsight targets, training noise, and the fusion arms."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mcgnn.configs.targets import TrackerConfig
from mcgnn.features.encoders import COLS, TOKENS_PER_STEP
from mcgnn.targets import batch as target_batch
from mcgnn.targets.geometry import centre_patches, patch_centres, patch_of_point
from mcgnn.targets.hindsight import ATTACK, EVENT_FRAME, GUI_OPEN, USE, clip_targets
from mcgnn.targets.tracker import KIND_ENTITY, KIND_GUI, TargetSet

DIM = 256  # random unit vectors this long have cosine ~0 ± 0.06, far below the thresholds


def _scene(n_steps: int, cells: list[list[int] | None], seed: int = 0) -> torch.Tensor:
    """``(n_steps, 576, DIM)`` unit tokens: random background, one object at ``cells[s]``."""
    gen = torch.Generator().manual_seed(seed)
    feats = torch.randn(n_steps, TOKENS_PER_STEP, DIM, generator=gen)
    obj = torch.randn(DIM, generator=gen)
    for s, where in enumerate(cells):
        if where:
            feats[s, where] = obj + 0.2 * torch.randn(len(where), DIM, generator=gen)
    return torch.nn.functional.normalize(feats, dim=-1)


def _block(row: int, col: int) -> list[int]:
    return [(row + dr) * COLS + col + dc for dr in (0, 1) for dc in (0, 1)]


def test_tracker_follows_a_moving_object():
    path = [_block(5, 3 + s) for s in range(8)]  # one column right per step
    feats = _scene(8, path)
    targets = TargetSet(3, TrackerConfig())
    targets.refresh(feats[0], tuple(patch_centres()[path[0][0]]), [])
    for s in range(1, 8):
        targets.advance(feats[s], (0.0, 0.0))
        slot = targets.slots[0]
        assert slot.kind == KIND_ENTITY
        assert slot.visible
        assert set(torch.nonzero(slot.mask).view(-1).tolist()) == set(path[s])
        assert slot.bearing is not None
        assert slot.age == 0


def test_lost_target_keeps_a_dead_reckoned_bearing_then_is_redetected():
    cells = [_block(8, 15), _block(8, 15), None, None, _block(2, 28)]
    feats = _scene(5, cells)
    targets = TargetSet(1, TrackerConfig())
    targets.refresh(feats[0], tuple(patch_centres()[cells[0][0]]), [])
    targets.advance(feats[1], (0.0, 0.0))
    before = targets.slots[0].bearing
    assert before is not None
    targets.advance(feats[2], (0.0, 30.0))  # turned right 30° and the object is gone
    slot = targets.slots[0]
    assert not slot.visible
    assert slot.age == 1
    assert slot.bearing == pytest.approx((before[0], before[1] - 30.0))
    targets.advance(feats[3], (1.0, 0.0))
    assert slot.age == 2
    assert slot.bearing == pytest.approx((before[0] - 1.0, before[1] - 30.0))
    targets.advance(feats[4], (0.0, 0.0))  # back in view far away: global re-detection
    assert targets.slots[0].visible
    assert set(torch.nonzero(targets.slots[0].mask).view(-1).tolist()) == set(cells[4])


def test_gated_tracker_never_reacquires_by_itself_and_obeys_lose():
    """With System 2 authoritative (reacquire=False), the same scene as above is not
    re-acquired at step 4 (a match far away could be another object), and System 2's
    "not in view" clears a target the tracker still follows, keeping its bearing."""
    cells = [_block(8, 15), _block(8, 15), None, None, _block(2, 28)]
    feats = _scene(5, cells)
    targets = TargetSet(1, TrackerConfig(), reacquire=False)
    targets.refresh(feats[0], tuple(patch_centres()[cells[0][0]]), [])
    targets.advance(feats[1], (0.0, 0.0))
    assert targets.slots[0].visible  # still followed locally
    seen_bearing = targets.slots[0].bearing
    targets.lose()
    slot = targets.slots[0]
    assert not slot.visible
    assert slot.bearing == seen_bearing
    for s in (2, 3, 4):
        targets.advance(feats[s], (0.0, 0.0))
    assert not targets.slots[0].visible  # no re-detection at step 4
    assert targets.slots[0].bearing == pytest.approx(seen_bearing)
    targets.refresh(feats[4], tuple(patch_centres()[cells[4][0]]), [])  # System 2 sees it
    assert set(torch.nonzero(targets.slots[0].mask).view(-1).tolist()) == set(cells[4])


def test_menu_clicks_replace_entities_and_stay_put():
    feats = _scene(2, [None, None])
    targets = TargetSet(3, TrackerConfig())
    targets.refresh(feats[0], None, [(30.0, 50.0), (110.0, 50.0)])
    targets.advance(feats[1], (5.0, 5.0))
    obs = targets.observe()
    assert obs["kind"].tolist() == [KIND_GUI, KIND_GUI, 0]
    assert obs["mask"][0].nonzero()[0].tolist() == [patch_of_point(30.0, 50.0)]
    assert obs["screen"][1] == pytest.approx((2 * 110 / 640 - 1, 2 * 50 / 360 - 1))
    targets.refresh(feats[1], None, [])  # menu closed: no clicks, the targets clear
    assert targets.observe()["kind"].tolist() == [0, 0, 0]


def _actions(n_frames: int) -> np.ndarray:
    return np.zeros((n_frames, 22), dtype=np.float32)


def test_hindsight_world_targets_come_from_the_crosshair_at_the_last_hit():
    n_steps, ticks = 24, 4
    # The sheep sits at the crosshair at the hit, and drifts left before it.
    cells = [_block(8, max(0, 15 - (21 - s))) if s <= 21 else _block(8, 15) for s in range(n_steps)]
    feats = _scene(n_steps, cells)
    actions = _actions(n_steps * ticks)
    actions[84:87, ATTACK] = 1  # last attack before the event: frame 84 = step 21
    actions[95, ATTACK] = 1  # after the event: ignored
    state = np.zeros((n_steps * ticks, 6), dtype=np.float32)
    res = clip_targets(feats, actions, state, "kill_entity:sheep", ticks, 5, 3, TrackerConfig())
    assert res["hit_step"] == 21 == 84 // ticks
    assert EVENT_FRAME >= 84
    assert set(np.nonzero(res["hind_mask"][21])[0]) >= set(centre_patches()) & set(cells[21])
    for s in range(n_steps):  # tracked back along the drift
        assert set(np.nonzero(res["hind_mask"][s])[0]) == set(cells[s])
    assert res["kind"][:, 0].tolist() == [KIND_ENTITY] * n_steps
    assert res["visible"][:, 0].all()


def test_hindsight_menu_targets_are_the_next_clicks():
    n_steps, ticks = 12, 4
    feats = _scene(n_steps, [None] * n_steps)
    actions = _actions(n_steps * ticks)
    state = np.zeros((n_steps * ticks, 6), dtype=np.float32)
    state[:, GUI_OPEN] = 1
    state[:, 2:4] = (100.0, 60.0)
    for frame, xy in ((6, (200.0, 100.0)), (30, (300.0, 120.0))):
        actions[frame : frame + 2, USE if frame == 30 else ATTACK] = 1
        state[frame, 2:4] = xy
    res = clip_targets(
        feats, actions, state, "craft_item:crafting_table", ticks, 5, 3, TrackerConfig()
    )
    # Tick 0 (frame 0) sees both upcoming clicks; tick 5 (frame 20) only the second.
    assert res["kind"][0].tolist() == [KIND_GUI, KIND_GUI, 0]
    assert res["kind"][4].tolist() == [KIND_GUI, KIND_GUI, 0]  # unchanged between ticks
    assert res["kind"][5].tolist() == [KIND_GUI, 0, 0]
    assert res["mask"][5, 0].nonzero()[0].tolist() == [patch_of_point(300.0, 120.0)]
    assert res["kind"][10].tolist() == [0, 0, 0]  # tick 10 (frame 40): no clicks left
    assert res["cursor"][0].tolist() == [100.0, 60.0]


def test_noise_shifts_and_drops_whole_slots():
    k, w = 3, 4
    stored = {
        "kind": np.full((w, k), KIND_ENTITY, np.int8),
        "mask": np.packbits(np.zeros((w, k, 576), bool), axis=-1),
        "visible": np.ones((w, k), bool),
        "has_bearing": np.ones((w, k), bool),
        "bearing": np.zeros((w, k, 2), np.float32),
        "age": np.zeros((w, k), np.int16),
        "screen": np.zeros((w, k, 2), np.float32),
        "cursor": np.zeros((w, 2), np.float32),
    }
    full = np.zeros((w, k, 576), bool)
    full[:, :, 5 * COLS + 7] = True
    stored["mask"] = np.packbits(full, axis=-1)
    out = target_batch.window(
        stored, slice(0, w), np.array([False, True, False]), np.array([[1, -1], [0, 0], [0, 0]])
    )
    assert out["mask"][0, 0].nonzero()[0].tolist() == [6 * COLS + 6]
    assert out["bearing"][0, 0, 0] > 0
    assert out["bearing"][0, 0, 1] < 0
    assert not out["mask"][:, 1].any()
    assert (out["kind"][:, 1] == 0).all()
    assert out["mask"][0, 2].nonzero()[0].tolist() == [5 * COLS + 7]
    edge = target_batch._shift_mask(full[:, 0], 0, 40)  # shifted off the grid
    assert not edge.any()


def write_fake_targets(extract_dir: Path, targets_dir: Path) -> None:
    """Random targets, row-aligned with every fake extract shard."""
    rng = np.random.default_rng(1)
    (targets_dir / "shards").mkdir(parents=True, exist_ok=True)
    for path in sorted((extract_dir / "shards").glob("shard-*.labels.npz")):
        with np.load(path) as z:
            n = int(z["n_steps"].sum())
        mask = rng.random((n, 3, 576)) < 0.02
        np.savez(
            targets_dir / "shards" / path.name.replace(".labels.npz", ".targets.npz"),
            kind=rng.integers(0, 3, (n, 3)).astype(np.int8),
            mask=np.packbits(mask, axis=-1),
            visible=mask.any(-1),
            has_bearing=rng.random((n, 3)) < 0.8,
            bearing=rng.normal(0, 20, (n, 3, 2)).astype(np.float32),
            age=rng.integers(0, 10, (n, 3)).astype(np.int16),
            screen=rng.uniform(-1, 1, (n, 3, 2)).astype(np.float32),
            cursor=rng.uniform(0, 300, (n, 2)).astype(np.float32),
            hind_mask=np.packbits(mask[:, 0], axis=-1),
            hind_visible=mask[:, 0].any(-1),
            hit_step=np.full(3, -1),
        )


@pytest.mark.slow
@pytest.mark.parametrize("fusion", ["b0", "feature", "graph", "graph_full", "graph_random"])
def test_training_runs_with_each_fusion_arm(
    tmp_path: Path, fusion: str, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("minestudio", exc_type=ImportError)
    import functools

    from fakes import write_shards

    import mcgnn.stages.train as stage
    from mcgnn.configs.train import TrainConfig
    from mcgnn.policy import PolicyConfig

    # A small policy: 576 tokens at full width under CPU bfloat16 autocast takes minutes.
    small = functools.partial(PolicyConfig, d_model=32, heads=2, router_layers=1, temporal_layers=1)
    monkeypatch.setattr(stage, "PolicyConfig", small)

    feats, tdir = tmp_path / "extract", tmp_path / "targets"
    write_shards(feats, tokens=TOKENS_PER_STEP)
    write_fake_targets(feats, tdir)
    cfg = TrainConfig(
        epochs=1, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=4, fusion=fusion
    )
    out = tmp_path / "train"
    out.mkdir()
    metrics = stage.run(cfg, [(feats, feats, tdir)], out, torch.device("cpu"))
    assert np.isfinite(metrics["best_val_loss"])
    saved = torch.load(out / "policy.pt")
    assert saved["config"]["fusion"] == fusion
    last = metrics["per_target_event_val"]["craft_item:crafting_table"]
    assert last["aim_step_err_deg"] is not None
    assert last["click_steps"] >= 0
    with pytest.raises(ValueError, match="disagree on targets"):
        stage.run(cfg, [(feats, feats)], tmp_path / "x", torch.device("cpu"))


@pytest.mark.slow
def test_training_runs_with_instructions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """E4-min: graph_full plus the instruction node trains end to end on fake shards."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import functools

    from fakes import write_shards

    import mcgnn.stages.train as stage
    from mcgnn.configs.train import TrainConfig
    from mcgnn.policy import PolicyConfig

    small = functools.partial(PolicyConfig, d_model=32, heads=2, router_layers=1, temporal_layers=1)
    monkeypatch.setattr(stage, "PolicyConfig", small)
    feats, tdir = tmp_path / "extract", tmp_path / "targets"
    write_shards(feats, tokens=TOKENS_PER_STEP)
    write_fake_targets(feats, tdir)
    cfg = TrainConfig(
        epochs=1, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=4,
        fusion="graph_full", instructions=True, instruction_skip=True,
        action_instructions=True,
    )  # fmt: skip
    out = tmp_path / "train"
    out.mkdir()
    metrics = stage.run(cfg, [(feats, feats, tdir)], out, torch.device("cpu"))
    assert np.isfinite(metrics["best_val_loss"])
    saved = torch.load(out / "policy.pt")
    assert saved["config"]["instructions"] is True
    assert saved["config"]["instruction_skip"] is True
    assert "instr_skip.weight" in saved["policy"]
    assert saved["config"]["instruction_slots"] == 2
    assert saved["policy"]["fusion.instr_table"].shape[0] == 8  # camera and action phrases
    assert "fusion.instr_table" in saved["policy"]  # the text vectors travel with the checkpoint


@pytest.mark.parametrize("skip", [False, True])
def test_instruction_steers_the_camera_after_training(skip):
    """Known answer: when the instruction alone decides the camera move, the policy must follow it.

    Random tokens, fixed; the camera label is the class turning most left under
    "turn left a lot" and most right under "turn right a lot". After a short
    fit, switching only the instruction must flip the predicted yaw.
    """
    from mcgnn.fusion import Targets
    from mcgnn.instructions import LEFT as LEFT_LOT
    from mcgnn.instructions import RIGHT as RIGHT_LOT
    from mcgnn.objectives import CameraLookup
    from mcgnn.policy import Policy, PolicyConfig, bc_loss

    torch.manual_seed(0)
    cfg = PolicyConfig(
        n_tasks=2, feature_dim=8, d_model=32, heads=2, router_layers=1, temporal_layers=1,
        fusion="graph_full", instructions=True, dropout=0.0, instruction_skip=skip,
    )  # fmt: skip
    policy = Policy(cfg)
    lookup = CameraLookup.build(torch.device("cpu"))
    yaw = lookup.centres[lookup.joint_to_bins[:, 1]]  # (121,) degrees per joint class
    pitch = lookup.centres[lookup.joint_to_bins[:, 0]]
    flat = pitch.abs() < 1e-6
    left = int(torch.where(flat, yaw, torch.inf).argmin())
    right = int(torch.where(flat, yaw, -torch.inf).argmax())
    b, s, ticks = 8, 3, cfg.ticks_per_step
    feats = torch.randn(b, s, 576, 8)
    k = cfg.max_targets
    targets = Targets(
        torch.zeros(b, s, k, dtype=torch.long), torch.zeros(b, s, k, 576, dtype=torch.bool),
        torch.zeros(b, s, k, dtype=torch.bool), torch.zeros(b, s, k, dtype=torch.bool),
        torch.zeros(b, s, k, 2), torch.zeros(b, s, k), torch.zeros(b, s, k, 2),
    )  # fmt: skip
    instr = torch.tensor([LEFT_LOT, RIGHT_LOT] * (b // 2))[:, None].expand(b, s)
    camera = torch.where(instr == LEFT_LOT, left, right)[..., None].expand(b, s, ticks)
    buttons = torch.zeros(b, s, ticks, dtype=torch.long)
    valid = torch.ones(b, s, ticks, dtype=torch.bool)
    task = torch.ones(b, dtype=torch.long)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(60):
        bl, co = policy(feats, task, targets, None, instr)
        loss = bc_loss(bl, co, buttons, camera, valid, lookup.null_joint)["camera_nll"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    policy.eval()
    with torch.no_grad():
        swapped = torch.where(instr == LEFT_LOT, RIGHT_LOT, LEFT_LOT)
        _, co_same = policy(feats, task, targets, None, instr)
        _, co_swap = policy(feats, task, targets, None, swapped)
    yaw_same = (co_same.softmax(-1) @ yaw)[:, -1, 0]  # expected yaw, last step, first tick
    yaw_swap = (co_swap.softmax(-1) @ yaw)[:, -1, 0]
    is_left = instr[:, 0] == LEFT_LOT
    assert (yaw_same[is_left] < 0).all()
    assert (yaw_same[~is_left] > 0).all()
    assert (yaw_swap[is_left] > 0).all()
    assert (yaw_swap[~is_left] < 0).all()
    with pytest.raises(ValueError, match="reads instructions"):
        policy(feats, task, targets)
