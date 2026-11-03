"""Start proposal trainings on a deployed app, so they outlive the machine that starts them.

The training counterpart of ``scripts/spawn_evaluations.py`` (see it for why):

    modal deploy src/mcgnn/modal_proposal.py   # once per code change
    python scripts/spawn_training.py 6          # returns at once

One call of ``modal_e5.e5_train`` with exactly the arguments ``modal_proposal.train``
passes, so the key is the same. The workspace is the one whose keys are in
``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` (training needs the user's: the
features are on its Volume). Prints the call id; the run's key and record land
on the Volume as usual (``TRAINED`` lines in the app's logs).
"""

from __future__ import annotations

import sys

import modal

from mcgnn import proposal


def main(names: list[str]) -> None:
    """Spawn one training call for the named experiments (module docstring)."""
    train = modal.Function.from_name("mcgnn-proposal", "e5_train")
    specs = [proposal.experiment(n).spec for n in names]
    call = train.spawn(",".join(specs), seed=proposal.SEED, parallel=True)
    print("SPAWNED", ",".join(names), call.object_id, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
