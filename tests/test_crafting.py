"""The relational crafting experiment's pure-Python parts (no simulator, no downloads)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.crafting import layout, parse, recipes
from mcgnn.crafting.executor import PARK, Executor
from mcgnn.crafting.frames import has_tooltip, under_pointer
from mcgnn.crafting.graph import EQUAL, TO_OUTPUT, Thresholds, batch_edges, fixed_edges
from mcgnn.crafting.layout import CENTRES, HELD_NODE, N_NODES
from mcgnn.crafting.oracle import plan
from mcgnn.crafting.task import Layout


def _episode(clicks: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic GameWAM actions and cursor for scripted clicks: 6 ticks of move, rest, press."""
    actions, cursor, pos = [], [], np.array([320.0, 180.0])
    for button, slot in clicks:
        goal = CENTRES[slot].astype(float)
        for k in range(6):
            a = np.zeros(22, np.float32)
            a[0], a[1] = 1.0, 1.0  # any non-zero camera: the cursor is moving
            actions.append(a)
            cursor.append(pos + (goal - pos) * k / 6)
        pos = goal
        for k in range(2 + 4 + 1):
            a = np.zeros(22, np.float32)
            if 2 <= k < 6:
                a[parse.LEFT if button == "L" else parse.RIGHT] = 1
            actions.append(a)
            cursor.append(pos.copy())
    return np.stack(actions), np.stack(cursor)


def test_layout_round_trips_minestudio_slots():
    for slot in range(10, 46):
        assert layout.slot_of_mc(layout.mc_slot(slot)) == slot
    for slot in range(layout.N_SLOTS):
        assert layout.slot_at(*CENTRES[slot]) == slot
    assert layout.slot_at(246, 139) == -1  # the recipe-book button is no slot


def test_parser_reads_the_script_pattern():
    # iron pickaxe: pick iron (slot 14) into cell 0, two more, put back, sticks, output.
    clicks = [("L", 14), ("R", 0), ("R", 1), ("R", 2), ("L", 12), ("L", 17), ("R", 4), ("R", 7),
              ("L", 9), ("L", 42)]  # fmt: skip
    ds = parse.decisions(*_episode(clicks))
    got = [(d.source, d.target) for d in ds]
    assert got == [(14, 0), (HELD_NODE, 1), (HELD_NODE, 2), (HELD_NODE, 12), (17, 4),
                   (HELD_NODE, 7), (9, 42), (parse.STOP, parse.STOP)]  # fmt: skip
    assert [d.holding for d in ds] == [False, True, True, True, False, True, True, False]
    assert all(d.tick < d.press for d in ds[:-1])


def test_parser_single_items_and_a_stack_that_runs_out():
    # Single sticks placed with left clicks; then iron runs out and the output is taken.
    clicks = [("L", 20), ("L", 4), ("L", 21), ("L", 7), ("L", 14), ("R", 0), ("R", 1), ("R", 2),
              ("L", 9), ("L", 30)]  # fmt: skip
    got = [(d.source, d.target) for d in parse.decisions(*_episode(clicks))]
    assert got == [(20, 4), (21, 7), (14, 0), (HELD_NODE, 1), (HELD_NODE, 2), (9, 30),
                   (parse.STOP, parse.STOP)]  # fmt: skip


def test_parser_rejects_what_the_script_never_does():
    with pytest.raises(parse.ParseError):
        parse.decisions(*_episode([("R", 14)]))  # a right click outside the grid


def test_recipes_and_split():
    assert len(recipes.all_recipes()) == 41
    assert set(recipes.HELD_OUT) <= set(recipes.all_recipes())
    assert recipes.cells("stone_hoe") == {
        0: "cobblestone",
        1: "cobblestone",
        4: "stick",
        7: "stick",
    }
    assert recipes.ingredients("diamond_chestplate") == {"diamond": 8}
    assert recipes.task_text("iron_axe") == "Craft an iron axe."


def test_oracle_plan_moves_every_ingredient():
    lay = Layout("diamond_pickaxe", 0, {40: ("diamond", 4), 12: ("stick", 2)})
    p = plan(lay)
    assert p[0] == (40, 0)
    assert p[:4] == [(40, 0), (HELD_NODE, 1), (HELD_NODE, 2), (HELD_NODE, 40)]  # rest put back
    assert p[4:6] == [(12, 4), (HELD_NODE, 7)]
    assert p[-1] == (parse.STOP, parse.STOP)


def test_executor_clicks_and_parks():
    ex = Executor()
    noop = {"camera": np.zeros(2), "attack": 0, "use": 0}
    ticks = ex.ticks(14, 0, noop)
    assert ex.log == [("L", 14), ("R", 0)]
    assert ex.cursor == PARK
    moved = np.sum([t["camera"] for t in ticks], 0)
    # The camera deltas add up to the move from the start to the park, in degrees.
    assert moved[1] == pytest.approx((PARK[0] - 320) * 0.144)
    assert moved[0] == pytest.approx((PARK[1] - 180) * 0.145)
    assert not under_pointer(PARK).any()  # parked, the pointer covers no slot


def test_tooltip_detector():
    plain = np.full((2, 16, 16, 3), 139, np.uint8)
    tip = plain.copy()
    tip[1, :6] = (16, 0, 16)
    assert has_tooltip(plain).tolist() == [False, False]
    assert has_tooltip(tip).tolist() == [False, True]


def test_graph_edges():
    _, typ = fixed_edges()
    assert (typ < 8).sum() == 40  # 8-neighbour pairs of a 3×3 grid, both ways
    assert (typ == TO_OUTPUT).sum() == 9
    basis = torch.eye(8)
    th = Thresholds(basis[0].numpy(), basis[1].numpy())  # code centres: empty, other
    v = basis[0].repeat(1, N_NODES, 1)  # every slot empty
    v[0, 3] = v[0, 20] = basis[2]  # the same item in cell 3 and inventory slot 20
    v[0, 21] = basis[3]  # another item
    v[0, 30] = v[0, 31] = basis[1]  # two unknown items: no edge between them
    _, e, t = batch_edges(v, th)
    assert sorted(e[:, t == EQUAL].T.tolist()) == [[3, 20], [20, 3]]


@pytest.mark.parametrize(
    "arm",
    [
        "gps_plain",
        "gps_slot_ids",
        "gps_gine",
        "tconv_cand",
        "json",
        "gps_gine_offset",
        "gps_gine_rwse",
    ],
)
def test_arms_learn_a_batch(arm):
    from mcgnn.crafting.arms import build

    torch.manual_seed(0)
    th = Thresholds(np.eye(1024)[0], np.eye(1024)[1])
    p = build(arm, th)
    v = torch.randn(8, N_NODES, 1024)
    g = torch.randn(8, 1024)
    src = torch.tensor([3, HELD_NODE, -1, 9, 12, 14, HELD_NODE, 20])
    tgt = torch.tensor([0, 1, -1, 30, 4, 7, 2, 0])
    opt = torch.optim.Adam(p.parameters(), lr=1e-3)
    first = None
    for _ in range(60):
        loss, _ = p.loss(v, g, src, tgt)
        first = first if first is not None else float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.2 * first  # it can fit a batch
    s, t = p.decide(v, g)
    assert (t[s >= 0] != s[s >= 0]).all()  # never the source as its own target


def test_transforms_are_the_placements_minecraft_accepts():
    from mcgnn.crafting.recipes import IDENTITY, map_cell, transforms

    assert transforms("iron_pickaxe") == [IDENTITY]  # fills the grid's width and height
    shovel = transforms("golden_shovel")
    assert len(shovel) == 3  # one column, three places
    assert shovel[0] == IDENTITY
    axe = {
        tuple(sorted(map_cell(c, t) for c in recipes.cells("iron_axe")))
        for t in transforms("iron_axe")
    }
    assert len(axe) == 4  # two columns × mirrored or not, all distinct
    assert map_cell(2, (False, 0, 1)) == -1  # pushed off the grid


def test_placement_augmentation_moves_grid_and_target_together():
    from mcgnn.crafting import train

    e = 0
    codes = np.full((1, N_NODES), e)
    codes[0, 0] = 5  # an item in cell 0 (a shovel's material, row 0)
    target = np.array([3])  # the next stick goes below it
    recipe = np.array([recipes.all_recipes().index("iron_shovel")])
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(30):
        c, t = codes.copy(), target.copy()
        train.place(c, t, recipe, e, rng)
        col = int(np.flatnonzero(c[0, :9] == 5)[0])
        assert t[0] == col + 3  # the target moved with the item
        assert (c[0, 9:] == codes[0, 9:]).all()  # nothing outside the grid moves
        seen.add(col)
    assert seen == {0, 1, 2}


def test_candidate_edges_join_every_source_to_every_grid_cell():
    from mcgnn.crafting.graph import CANDIDATE, CANDIDATE_BACK

    th = Thresholds(np.eye(8)[0], np.eye(8)[1])
    v = torch.eye(8)[0].repeat(1, N_NODES, 1)
    _, e, t = batch_edges(v, th, candidates=True)
    forward = e[:, t == CANDIDATE]
    assert forward.shape[1] == (36 + 1) * 9  # 27 inventory + 9 hotbar + held, × 9 cells
    assert (forward[1] < 9).all()
    assert (forward[0] >= 10).all()
    assert (t == CANDIDATE_BACK).sum() == forward.shape[1]


def test_offset_bias_and_rwse_shapes():
    from mcgnn.crafting.arms.gps import GRID_OFFSETS

    assert GRID_OFFSETS[0, 0] == 12  # (0, 0) offset, the middle of the 5 × 5 table
    assert GRID_OFFSETS[0, 8] == 24  # cell 0 → cell 8: (+2, +2)
    assert GRID_OFFSETS[8, 0] == 0
