"""An evaluation's libraries are checked against its training run's (``run_environment``)."""

from __future__ import annotations

from mcgnn.run_environment import MATCHED_PACKAGES, RECORDED_PACKAGES, mismatched_packages


def test_every_matched_package_is_recorded():
    assert set(MATCHED_PACKAGES) <= set(RECORDED_PACKAGES)


def test_a_differing_version_is_reported_and_an_unrecorded_one_is_not():
    trained = {"torch": "2.8.0", "transformers": "4.56.1", "numpy": "1.26.4", "av": "12"}
    assert mismatched_packages(trained, {**trained, "av": "13"}) == {}  # av is not matched
    here = {**trained, "transformers": "5.19.0", "torch_geometric": "2.8.0"}
    # torch_geometric: not in the older training record, so not compared.
    assert mismatched_packages(trained, here) == {"transformers": ("4.56.1", "5.19.0")}
    assert mismatched_packages(trained, {"torch": "2.8.0"})["numpy"] == ("1.26.4", None)
