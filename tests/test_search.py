"""Known answers for the code-owned search memory (mcgnn.evaluation.search)."""

from __future__ import annotations

from mcgnn.evaluation.search import FIRST_SIDE, SWEEP_DEG, Search
from mcgnn.instructions import DOWN, LEFT, NONE, RIGHT

PERIOD = 5


def test_a_fresh_exit_starts_a_sweep_that_outlasts_the_bearing():
    search = Search()
    search.seen(10)
    # Qwen: it just left by the right edge (seen 5 steps ago, so the exit is fresh).
    assert search.instruction(15, PERIOD, None, "right") == RIGHT
    for _ in range(5):
        search.moved(6.0)  # the agent turns right 6 deg per step
    # Next tick: no exit reported, the dead-reckoned bearing is now in the centre, but the
    # sweep continues the same way (the sheep moved on).
    assert search.instruction(20, PERIOD, (0.0, 2.0), None) == RIGHT
    assert search.turned == 30.0


def test_a_stale_exit_is_ignored():
    search = Search()
    search.seen(0)
    assert search.recent(5, PERIOD)
    assert not search.recent(6, PERIOD)
    # Seen at step 0 only; at step 20 Qwen still claims an exit to the left: stale. With no
    # bearing and no sweep under way there is nothing to do.
    assert search.instruction(20, PERIOD, None, "left") == NONE


def test_the_last_confirmed_bearing_sets_the_turn():
    search = Search()
    search.seen(0)
    assert search.instruction(10, PERIOD, (30.0, 0.0), None) == DOWN  # vertical: no sweep
    assert search.side is None
    assert search.instruction(15, PERIOD, (0.0, -40.0), None) == LEFT
    assert search.side == "left"


def test_a_sweep_is_not_turned_back_by_an_older_bearing():
    """Seen ahead, then reported leaving by the left edge: the agent turns left past the
    old bearing, which now lies to its right. The newer exit keeps the sweep going left."""
    search = Search()
    search.seen(0)
    assert search.instruction(5, PERIOD, (0.0, 0.0), "left") == LEFT
    search.moved(-30.0)
    assert search.instruction(10, PERIOD, (0.0, 30.0), None) == LEFT


def test_a_sweep_gives_up_after_a_full_turn_until_the_next_sighting():
    search = Search()
    search.seen(0)
    assert search.instruction(5, PERIOD, None, "left") == LEFT
    search.moved(-(SWEEP_DEG - 1.0))
    assert search.instruction(10, PERIOD, None, None) == LEFT
    search.moved(-2.0)
    assert search.instruction(15, PERIOD, None, None) == NONE
    assert search.instruction(20, PERIOD, None, None) == NONE  # stays given up
    search.seen(25)
    assert search.side is None
    assert not search.gave_up


def test_never_seen_sweeps_the_first_side_once():
    search = Search()
    first = RIGHT if FIRST_SIDE == "right" else LEFT
    assert search.instruction(0, PERIOD, None, None) == first
    search.moved(SWEEP_DEG if FIRST_SIDE == "right" else -SWEEP_DEG)
    assert search.instruction(5, PERIOD, None, None) == NONE
    assert search.instruction(10, PERIOD, None, None) == NONE


def test_turning_away_from_the_sweep_does_not_count():
    search = Search()
    search.seen(0)
    search.instruction(5, PERIOD, None, "right")
    search.moved(-20.0)  # the agent turned left instead
    assert search.turned == -20.0
