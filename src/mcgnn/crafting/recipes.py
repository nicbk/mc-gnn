"""The experiment's recipes: material × tool/armour shapes, the split, and the task text.

The 39 recipes of C10 (features/relational-crafting/index.md) plus the two
pickaxes the dataset lacks. A recipe is a material and a shape; the shape is
its grid pattern, written left-aligned and top-aligned as the dataset's script
places it (``M``: the material, ``S``: a stick, ``.``: empty). Minecraft
accepts a shape anywhere in the grid; the oracle (``oracle``) uses these cells.

Materials as the dataset shows them (first frames of wooden, stone, golden and
leather episodes, 2026-11-06): oak planks, cobblestone, iron ingots, gold
ingots, diamonds, leather.
"""

from __future__ import annotations

MATERIALS = {
    "wooden": "oak_planks",
    "stone": "cobblestone",
    "iron": "iron_ingot",
    "golden": "gold_ingot",
    "diamond": "diamond",
    "leather": "leather",
}
TOOLS = ("pickaxe", "axe", "shovel", "hoe", "sword")
ARMOUR = ("helmet", "chestplate", "leggings", "boots")
SHAPES = {
    "pickaxe": ("MMM", ".S.", ".S."),
    "axe": ("MM.", "MS.", ".S."),
    "shovel": ("M..", "S..", "S.."),
    "hoe": ("MM.", ".S.", ".S."),
    "sword": ("M..", "M..", "S.."),
    "helmet": ("MMM", "M.M", "..."),
    "chestplate": ("M.M", "MMM", "MMM"),
    "leggings": ("MMM", "M.M", "M.M"),
    "boots": ("M.M", "M.M", "..."),
}
# Which materials each family has (leather only makes armour; there is no stone armour).
TOOL_MATERIALS = ("wooden", "stone", "iron", "golden", "diamond")
ARMOUR_MATERIALS = ("leather", "iron", "golden", "diamond")

# C9 (user, 2026-11-06). The two pickaxes are absent from the dataset.
HELD_OUT = ("diamond_pickaxe", "wooden_pickaxe", "golden_shovel", "iron_helmet", "stone_hoe")
NOT_IN_DATA = ("diamond_pickaxe", "wooden_pickaxe")

# Items that appear in a recipe's inventory but in none of its cells, as the dataset shows some
# (string, logs, a pickaxe in a diamond-axe episode). The evaluation adds a few (``task``).
# Oak logs are left out: their crops are within the item codes' reject threshold of oak
# planks (``items``), so a log would read as planks.
DISTRACTORS = ("string", "feather", "flint", "coal", "wheat", "bone", "apple")


def all_recipes() -> list[str]:
    """Every recipe of the experiment, tools then armour: ``"<material>_<shape>"``."""
    return [f"{m}_{t}" for t in TOOLS for m in TOOL_MATERIALS] + [
        f"{m}_{a}" for a in ARMOUR for m in ARMOUR_MATERIALS
    ]


def split(recipe: str) -> tuple[str, str]:
    """``(material, shape)`` of ``"<material>_<shape>"``."""
    material, shape = recipe.rsplit("_", 1)
    if material not in MATERIALS or shape not in SHAPES:
        raise ValueError(f"not a recipe of this experiment: {recipe!r}")
    return material, shape


def cells(recipe: str) -> dict[int, str]:
    """``{grid slot (0-8): item}`` for the recipe's canonical placement."""
    material, shape = split(recipe)
    out = {}
    for r, row in enumerate(SHAPES[shape]):
        for c, ch in enumerate(row):
            if ch != ".":
                out[3 * r + c] = MATERIALS[material] if ch == "M" else "stick"
    return out


def ingredients(recipe: str) -> dict[str, int]:
    """``{item: count}`` the recipe consumes."""
    out: dict[str, int] = {}
    for item in cells(recipe).values():
        out[item] = out.get(item, 0) + 1
    return out


def task_text(recipe: str) -> str:
    """The evaluation's task text (and one of training's): ``"Craft a diamond pickaxe."``."""
    words = recipe.replace("_", " ")
    return f"Craft {'an' if words[0] in 'aeiou' else 'a'} {words}."


# C15 (user, 2026-11-07): three disjoint held-out folds of the dataset's recipes. Fold 0 is
# C9's split; folds 1 and 2 were chosen by a seeded search (agent, 2026-11-07) with C9's rule:
# each held-out recipe's material is in >= 3 training recipes and its shape has >= 2 other
# materials in training. The two pickaxes absent from the data are held out in every fold.
FOLDS = (
    ("golden_shovel", "iron_helmet", "stone_hoe"),
    ("diamond_shovel", "golden_helmet", "iron_chestplate", "leather_boots", "stone_axe"),
    ("diamond_hoe", "golden_boots", "iron_sword", "leather_chestplate", "stone_pickaxe"),
)


def held_out(fold: int) -> tuple[str, ...]:
    """The recipes a fold never trains on: its own and the two missing from the data."""
    return FOLDS[fold] + NOT_IN_DATA


Transform = tuple[bool, int, int]  # (mirror left-right, row shift, column shift)
IDENTITY: Transform = (False, 0, 0)


def map_cell(cell: int, t: Transform) -> int:
    """The grid cell (0-8) ``cell`` goes to under ``t`` (mirror first, then shift); -1 if off."""
    mirror, dr, dc = t
    r, c = divmod(cell, 3)
    c = 2 - c if mirror else c
    r, c = r + dr, c + dc
    return 3 * r + c if 0 <= r < 3 and 0 <= c < 3 else -1


def transforms(recipe: str) -> list[Transform]:
    """Every placement Minecraft accepts for ``recipe``, identity first.

    The shifts and left-right mirrors that keep its cells in the grid, each distinct cell
    layout once.

    Minecraft matches a shaped recipe anywhere in the grid and also mirrored left-right. The
    dataset only ever uses the canonical (identity) placement (C14).
    """
    want = cells(recipe)
    out, seen = [], set()
    for mirror in (False, True):
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                t = (mirror, dr, dc)
                moved = {map_cell(c, t): item for c, item in want.items()}
                if -1 in moved:
                    continue
                key = tuple(sorted(moved.items()))
                if key not in seen:
                    seen.add(key)
                    out.append(t)
    out.sort(key=lambda t: t != IDENTITY)
    return out
