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
