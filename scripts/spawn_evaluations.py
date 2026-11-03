"""Start the proposal's evaluations on a deployed app, so they outlive the machine that starts them.

``modal run --detach src/mcgnn/modal_proposal.py::evaluate`` keeps its app alive
only while the local client lives; when a cloud session's container was
reclaimed (2026-11-03, about 13:05 UTC), the apps it had started stopped
mid-evaluation. A deployed app does not depend on any client:

    modal deploy src/mcgnn/modal_proposal.py          # once per code change
    python scripts/spawn_evaluations.py 2 2a 4 5 5a   # returns at once

Each call is ``modal_e5.e5_evaluate`` with exactly the arguments
``modal_proposal.evaluate`` passes, so its key, and its resume from the trials a
cut-short attempt finished, are the same. The workspace is the one whose keys
are in ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET``. Prints each call's id;
results land in the evaluation's record as usual.
"""

from __future__ import annotations

import sys

import modal

from mcgnn import modal_e5, proposal


def main(names: list[str]) -> None:
    """Spawn one evaluation per experiment name (module docstring)."""
    evaluate = modal.Function.from_name("mcgnn-proposal", "e5_evaluate")
    for name in names:
        if name not in proposal.TRAINED:
            raise KeyError(f"experiment {name!r} has no training key in proposal.TRAINED yet")
        chosen = proposal.experiment(name)
        layers = modal_e5.E5_GRAPH_LAYERS[chosen.arm]
        call = evaluate.spawn(
            arm=f"{chosen.spec}@{layers}", train_key=proposal.TRAINED[name], **proposal.EVALUATION
        )
        print("SPAWNED", name, call.object_id, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
