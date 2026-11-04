"""The proposal's midpoint experiments, in one table (features/proposal-experiments/index.md).

The team's proposal (2026-11-03) lists the experiments; the user chose which
run for the milestone: experiments 1 to 5 with their (a) ablations, without
the (b) ablations, evaluated to 600 ticks (user, 2026-11-03). This module
says what each experiment is in this code: the System 1 arm
(``qwen_fusion.FABRIC_ARMS``, built by ``mcgnn.fabrics``) and the part of Qwen's graph it reads
(``graphs.views.GRAPH_VIEWS``). ``modal_proposal`` launches each experiment
by its name here, with the settings here.

Everything else is shared by every experiment, unchanged from E5's runs
(features/system2-graph/e5-results/index.md, "Setup"): the data (15.3 hours,
zombie clips held out), the training recipe (``modal_e5.e5_config``, seed
0), Qwen and its prompts, and the evaluation harness and worlds. Every arm
is trained on the current code, so with the training-loss fix (``3b72750``);
none reuses an E5 run (user, 2026-11-03).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    """One experiment: the arm, the view it reads, and what it tests (the proposal's words)."""

    arm: str  # qwen_fusion.FABRIC_ARMS (mcgnn.fabrics)
    view: str  # graphs.views.GRAPH_VIEWS
    tests: str

    @property
    def spec(self) -> str:
        """The arm as ``modal_e5.e5_train`` names it: ``"<arm>:<view>"``."""
        return f"{self.arm}:{self.view}"


EXPERIMENTS = {
    "1": Experiment(
        "gps_patches", "none",
        "a transformer from the DINOv3 patches to the action head, with no graph",
    ),
    "2": Experiment(
        "gps_graph", "full",
        "a fully connected transformer over the graph's nodes and edges, without their "
        "connectivity",
    ),
    "2a": Experiment("gps_graph", "commands", "experiment 2 with the command nodes only"),
    "3": Experiment(
        "gps_graph", "full_phrases",
        "experiment 2 with each command head merged with its arguments into one node",
    ),
    "3a": Experiment("gps_graph", "phrases", "experiment 3 with the command nodes only"),
    "4": Experiment(
        "gps_json", "full_json",
        "a fully connected transformer over the graph written as one JSON document",
    ),
    "4a": Experiment("gps_json", "commands_json", "experiment 4 with the command nodes only"),
    "5": Experiment(
        "gps_structure", "full",
        "experiment 2's graph transformer told the graph's structure (local message passing, "
        "structural encodings, attention biases)",
    ),
    "5a": Experiment("gps_structure", "commands", "experiment 5 with the command nodes only"),
    # Decided after 1-5's results (user, 2026-11-03; index.md, "Experiment 6").
    "6": Experiment(
        "tconv_temporal", "full",
        "a graph transformer along Qwen's edges with no base transformer and no vision skip: "
        "the patches reach the action only through Qwen's graph, which is linked to the "
        "previous three",
    ),
    # Decided 2026-11-04 (user; index.md, "Experiment 7").
    "7": Experiment(
        "gps_dual", "beliefs",
        "a vision subsystem (experiment 1's GPS over the CLS and patches) and a graph subsystem "
        "over Qwen's beliefs with no command, its tokens' random-walk encodings in their own "
        "channels; their action nodes summed",
    ),
}  # fmt: skip

SEED = 0  # one training seed per experiment, as in E5

# The evaluation every experiment gets (user, 2026-11-03; the rest as E5's runs): the two
# kill tasks, 30 trials each in its own world (the same worlds for every arm), no command
# history, 8 simulators, and every trial on video.
# Success is a kill within the 600-tick episode (user, 2026-11-03): the evaluation's
# ``successes``. Its ``successes_within_published`` also counts, from the same trials, the
# kills by tick 300 (the benchmark's published cap), only for comparison with published
# numbers.
EVALUATION = {
    "tasks": "kill_entity:sheep,kill_entity:zombie",
    "trials": 30,
    "workers": 8,
    "videos": 30,
    "max_steps": 600,
    "history_ticks": 0,
}

# Each experiment's training run key, filled in as its training finishes (status.md);
# evaluation reads the policy from here, so it cannot pick up a run nobody recorded.
TRAINED: dict[str, str] = {
    "1": "af2de5e7cbd074ff8c8f28ca82fd246ed11d21d07646c40f1100adb11e9ed1e2",  # val 6.098, $15.27, H200
    "2": "b14bd792d87bb5f19bad5fa488ebaeff7b4a0d5a299dce9743680a970ecf5b05",  # val 5.765, $3.70
    "2a": "29a53133cdb0ce5f7550b78a93342928c7dbe0cf4d38fc7cf29dafedc0cd2c64",  # val 5.664, $3.01
    "3": "3ade494b86ce314dfc7afd5ebf8281898a27be9eea34cb72c9a94421ef980822",  # val 5.768, $3.41
    "3a": "781230a49977718a41b7e6106f929e9914e288ae50ae8d68c8f2059c2d17e49e",  # val 5.649, $3.06
    "4": "a8b4a547ceda37bc6c22ae0006cbe2508131e644d9715c10dacea3bcd1c40b53",  # val 5.825, $12.22
    "5": "33eeb0447dbe8617e4deacef680d2af24a01cef27caf5ae481921682e1e55064",  # val 5.758, $4.31, H200
    "5a": "a473ede70ada26b07fd4216cad51870b713126c07630a0c0ebf8968ba2eb28b9",  # val 5.601, $3.29
    "6": "f51b12d8305c724b7b0beafaa17a3bdd2a91d5b7e0a18b1f9f917b72000b9ff2",  # val 5.969, $6.98
    "7": "e48d7a2c9e07beccf25c3e145d89c126b65e1e5e1d3693ff479dca760830987e",  # val 6.082, $9.62
}
# Each experiment's evaluation: (workspace, evaluation key), filled in as it finishes.
EVALUATED: dict[str, tuple[str, str]] = {
    # sheep 7/30 (6 by tick 300), zombie 26/30 (15 by 300); $0.81, no Qwen
    "1": ("nicbk", "67e282cd291fa4e398db3fdb95933ebaa75b1c585333e87ee59083400f8e604f"),
    # sheep 14/30 (11 by 300), zombie 21/30 (13 by 300); second attempt (the first's trials lost)
    "4": ("koa-lanakila-chang", "5d85ea3c32a747f054c27dbb305a24b9f8e170dced2a805cf0f97c898bcfb6b6"),
    # sheep 12/30 (12 by 300), zombie 16/30 (11 by 300); second attempt (the first's trials lost)
    "5a": (
        "koa-lanakila-chang",
        "7b13d3a0c6d6307107ebf276f7d794d8f82bcb0dceede53783594f1dd249cbb8",
    ),
    # sheep 13/30 (13 by 300), zombie 14/30 (10 by 300); resumed from 40 finished trials
    "2": ("koa-lanakila-chang", "06ed9295d204481eba3e3a7e07006221f871363d06b6b37e113fbdeccb2a770d"),
    # sheep 12/30 (11 by 300), zombie 14/30 (11 by 300); record written on its respawn
    "5": ("koa-lanakila-chang", "4dbad5ed726f61871dcf12ffb317fc80aa4ae3e658f6e8a0c34b2b1344dc8f0d"),
    # sheep 17/30 (14 by 300), zombie 18/30 (11 by 300); third attempt, resumed from 1 trial
    "3": ("koa-lanakila-chang", "b5572ff934bd367de68aa0412cdd684c777b3b278033daf33d7c7168d1d1c0da"),
    # sheep 14/30 (13 by 300), zombie 14/30 (12 by 300)
    "3a": (
        "koa-lanakila-chang",
        "4e4cf17a3568ba806d269b53aa863661c07c8a2af98f82ebb34d32a22d3498b9",
    ),
    # sheep 13/30 (12 by 300), zombie 11/30 (8 by 300); rerun from trial 0 (its first trials lost)
    "2a": (
        "koa-lanakila-chang",
        "6e8711a297296720704cfe4f87f3a746448933ced8ddd441860c4f40c9e82f23",
    ),
    # sheep 0/30 (0 by 300), zombie 7/30 (6 by 300); the user's training, the teammate's evaluation
    "7": (
        "koa-lanakila-chang",
        "aca8aa12b6fd4b634c373cd695fcc8e2ef8d2dec9194c07a74c1b4bfc67939af",
    ),
}


def experiment(name: str) -> Experiment:
    """The experiment called ``name`` ("1", "2a", ...); a clear error for any other name."""
    if name not in EXPERIMENTS:
        raise KeyError(f"no experiment {name!r}; the experiments are {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[name]


def names(text: str) -> list[str]:
    """``"1, 2,5"`` -> ``["1", "2", "5"]``, each checked to be an experiment."""
    out = [n.strip() for n in text.split(",") if n.strip()]
    for n in out:
        experiment(n)
    return out
