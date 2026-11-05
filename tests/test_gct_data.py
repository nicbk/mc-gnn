"""The graph-contrastive experiment's data path: pooled grid tokens and the window config."""

import torch

from mcgnn.features.grid import GRID_COLS, GRID_ROWS, pool_grid
from mcgnn.gct.data_config import FEATURES, PACK, WINDOWS


def test_pool_grid_averages_2x2_blocks_in_row_major_order():
    # Patch (r, c) of the 18x32 grid holds the value 100 r + c.
    rows, cols = torch.meshgrid(torch.arange(18.0), torch.arange(32.0), indexing="ij")
    patches = (100 * rows + cols).reshape(1, 576, 1)
    pooled = pool_grid(patches)
    assert pooled.shape == (1, GRID_ROWS * GRID_COLS, 1)
    # Pooled cell (r, c) averages patches (2r..2r+1, 2c..2c+1): 100 (2r + 0.5) + 2c + 0.5.
    for r, c in [(0, 0), (0, 15), (8, 0), (4, 7)]:
        assert pooled[0, GRID_COLS * r + c, 0] == 100 * (2 * r + 0.5) + 2 * c + 0.5


def test_config_is_consistent():
    assert WINDOWS.window_frames == 1200  # 60 s at 20 Hz
    assert PACK.n_packs % FEATURES.n_shards == 0
    assert sum(g.count for g in WINDOWS.groups) == 1500
    families = {e.split(":")[0] for g in WINDOWS.groups for e in g.events}
    assert families == {"kill_entity", "mine_block", "craft_item"}
