"""Launch the proposal's experiments on Modal: train them, then evaluate each (``mcgnn.proposal``).

Two commands, one per action. The workspace a command bills is the one whose
keys are in ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET`` when it is run
(research/compute-infrastructure/modal-from-cloud-session.md); which
workspace runs what is in features/proposal-experiments/index.md, "Budget".

    # Train experiments (comma-separated), each on its own H100, all at once:
    uv run modal run --detach src/mcgnn/modal_proposal.py::train --experiments 1,2,5

    # Evaluate one trained experiment (its key must be in proposal.TRAINED):
    uv run modal run --detach src/mcgnn/modal_proposal.py::evaluate --experiment 5

Both run on the local machine and call E5's Modal functions, which do the
work and are cached by key (``modal_e5.e5_train``, ``modal_e5.e5_evaluate``):
asking again for a finished run returns its stored result. Nothing here
chooses settings: the arms are ``proposal.EXPERIMENTS`` and the evaluation
is ``proposal.EVALUATION``.
"""

from __future__ import annotations

import json

import modal

from mcgnn import modal_e5, proposal

app = modal.App("mcgnn-proposal")
app.include(modal_e5.app)


@app.local_entrypoint()
def train(experiments: str) -> None:
    """Train the named experiments (``"1,2,5"``); prints each run's key when it finishes."""
    chosen = proposal.names(experiments)
    specs = [proposal.experiment(n).spec for n in chosen]
    for name, spec in zip(chosen, specs, strict=True):
        print("TRAINING", name, spec, flush=True)
    result = modal_e5.e5_train.remote(",".join(specs), seed=proposal.SEED, parallel=True)
    for name, spec in zip(chosen, specs, strict=True):
        print("TRAINED", name, json.dumps(result[spec]), flush=True)


@app.local_entrypoint()
def evaluate(experiment: str) -> None:
    """Evaluate one trained experiment with ``proposal.EVALUATION``; prints its successes."""
    if experiment not in proposal.TRAINED:
        raise KeyError(f"experiment {experiment!r} has no training key in proposal.TRAINED yet")
    chosen = proposal.experiment(experiment)
    layers = modal_e5.E5_GRAPH_LAYERS[chosen.arm]
    result = modal_e5.e5_evaluate.remote(
        arm=f"{chosen.spec}@{layers}", train_key=proposal.TRAINED[experiment],
        **proposal.EVALUATION,
    )  # fmt: skip
    summary = result.get("summary", result)
    print("EVALUATED", experiment, json.dumps({
        "key": result.get("key"), "cost_usd_est": result.get("cost_usd_est"),
        "per_task": summary.get("per_task"),
    }), flush=True)  # fmt: skip
