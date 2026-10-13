import numpy as np

from mcgnn.data_card import data_card


def test_data_card_counts_clips_steps_and_hours_by_family_and_event():
    events = [
        "kill_entity:sheep",
        "kill_entity:cow",
        "craft_item:crafting_table",
        "kill_entity:sheep",
    ]
    steps = np.array([24, 24, 150, 22])  # a 30 s window is 150 steps
    card = data_card(events, steps, np.array([0, 1, 2]), np.array([3]))
    train = card["train"]
    assert train["total"] == {"clips": 3, "steps": 198, "hours": round(198 * 0.2 / 3600, 3)}
    assert train["by_family"]["kill_entity"]["clips"] == 2
    assert train["by_family"]["craft_item"]["steps"] == 150
    assert set(train["by_event"]) == {
        "kill_entity:sheep",
        "kill_entity:cow",
        "craft_item:crafting_table",
    }
    assert card["val"]["total"]["clips"] == 1
    assert card["val"]["by_event"]["kill_entity:sheep"]["steps"] == 22
