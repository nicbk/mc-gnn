"""The proposal's experiment table (``mcgnn.proposal``): every experiment can be launched."""

from __future__ import annotations

import inspect

import pytest

from mcgnn import proposal
from mcgnn.graphs.views import GRAPH_VIEWS
from mcgnn.qwen_fusion import QWEN_ARMS


def test_the_table_holds_the_experiments_the_user_chose():
    """Experiments 1-5 and their (a) ablations; no (b) ablation (user, 2026-11-03); then
    experiment 6, decided after their results (user, 2026-11-03)."""
    assert list(proposal.EXPERIMENTS)[:10] == ["1", "2", "2a", "3", "3a", "4", "4a", "5", "5a", "6"]
    # Experiment 7, decided 2026-11-04: the dual fabric reading Qwen's beliefs only.
    assert list(proposal.EXPERIMENTS)[10:] == ["7"]
    assert (proposal.EXPERIMENTS["7"].arm, proposal.EXPERIMENTS["7"].view) == (
        "gps_dual",
        "beliefs",
    )
    assert (proposal.EXPERIMENTS["6"].arm, proposal.EXPERIMENTS["6"].view) == (
        "tconv_temporal", "full",
    )  # fmt: skip
    for e in proposal.EXPERIMENTS.values():
        assert e.arm in QWEN_ARMS
        assert e.view in GRAPH_VIEWS


def test_each_ablation_changes_only_the_view_of_its_experiment():
    """One variable per comparison: (a) keeps the arm and reads the commands only."""
    pairs = {"2a": "2", "3a": "3", "4a": "4", "5a": "5"}
    for ablation, base in pairs.items():
        assert proposal.EXPERIMENTS[ablation].arm == proposal.EXPERIMENTS[base].arm
    assert proposal.EXPERIMENTS["2a"].view == proposal.EXPERIMENTS["5a"].view == "commands"
    # Experiments 2 and 3 are one module, reading less or differently merged graphs;
    # experiment 5 reads the same views with the structure; experiment 1 reads no graph.
    assert {proposal.EXPERIMENTS[n].arm for n in ("2", "2a", "3", "3a")} == {"gps_graph"}
    assert proposal.EXPERIMENTS["5"].view == proposal.EXPERIMENTS["2"].view == "full"
    assert (proposal.EXPERIMENTS["1"].arm, proposal.EXPERIMENTS["1"].view) == (
        "gps_patches", "none",
    )  # fmt: skip


def test_every_experiment_is_a_valid_e5_arm_with_four_rounds():
    pytest.importorskip("modal")
    from mcgnn.modal_e5 import (
        E5_GRAPH_LAYERS,
        e5_config,
        e5_eval_config,
        reads_structure,
        split_arm,
    )

    for e in proposal.EXPERIMENTS.values():
        assert split_arm(e.spec) == (e.arm, e.view)
        cfg = e5_config(e.arm, proposal.SEED, e.view)
        assert (cfg.fusion, cfg.graph_view, cfg.graph_layers) == (e.arm, e.view, 4)
        assert cfg.cls_token  # every proposal arm reads DINOv3's CLS (user, 2026-11-03)
        assert E5_GRAPH_LAYERS[e.arm] == 4
        # Only experiment 6 drops commands, half its ticks (user, 2026-11-03).
        assert cfg.command_drop == (0.5 if e.arm == "tconv_temporal" else 0.0)
    with pytest.raises(ValueError, match="gps_json"):
        split_arm("gps_graph:full_json")  # a document is read by the JSON fabric only
    with pytest.raises(ValueError, match="gps_json"):
        split_arm("gps_json:full")
    with pytest.raises(ValueError, match="gps_patches"):
        split_arm("gps_graph:none")  # a graph fabric with no node to read
    with pytest.raises(ValueError, match="gps_patches"):
        split_arm("gps_patches:full")
    assert [n for n, e in proposal.EXPERIMENTS.items() if reads_structure(e.arm)] == [
        "5",
        "5a",
        "7",
    ]
    # The evaluation's settings are e5_evaluate's own arguments, and mean what they say.
    assert set(proposal.EVALUATION) <= set(inspect.signature(e5_eval_config).parameters)
    cfg = e5_eval_config(**proposal.EVALUATION)
    assert cfg.tasks == ("kill_entity:sheep", "kill_entity:zombie")
    assert (cfg.trials, cfg.max_steps_override, cfg.system2_history_ticks) == (30, 600, 0)


def test_an_unknown_experiment_is_refused_by_name():
    assert proposal.names(" 1, 2a,5 ") == ["1", "2a", "5"]
    with pytest.raises(KeyError, match="no experiment '2b'"):
        proposal.names("1,2b")
