"""Effective-batch loss and gradient equivalence, without simulator dependencies."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import torch
from fakes import write_shards
from test_train import _graphs  # pyright: ignore[reportPrivateUsage]

from mcgnn.camera import N_BINS
from mcgnn.configs.train import TrainConfig
from mcgnn.objectives import BCCounts, CameraLookup, bc_terms
from mcgnn.policy import FlowCameraHead, Policy, PolicyConfig

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def preserve_random_state() -> Iterator[None]:
    # Seeded local comparisons should not change later tests' random inputs.
    with torch.random.fork_rng(devices=[]):  # pyright: ignore[reportUnknownMemberType]
        yield


@pytest.fixture
def lookup() -> CameraLookup:
    ids = torch.arange(N_BINS**2)
    return CameraLookup(
        joint_to_bins=torch.stack([ids // N_BINS, ids % N_BINS], dim=1),
        bins_to_joint=ids.reshape(N_BINS, N_BINS),
        centres=torch.linspace(-10, 10, N_BINS),
        null_joint=0,
        camera_on=torch.ones(3, dtype=torch.bool),
    )


@pytest.mark.parametrize("head", ["joint", "factorised", "flow"])
@pytest.mark.parametrize("micro_batch", [1, 2, 3, 5])
@pytest.mark.parametrize("all_idle", [False, True])
def test_accumulated_terms_and_gradients_match_full_batch(
    head: str,
    micro_batch: int,
    all_idle: bool,
    lookup: CameraLookup,
    monkeypatch: pytest.MonkeyPatch,
):
    torch.manual_seed(7)  # pyright: ignore[reportUnknownMemberType]
    flow = FlowCameraHead(8, ticks=4, hidden=16, time_dim=8)
    policy = cast(
        "Policy", SimpleNamespace(cfg=SimpleNamespace(camera_head=head), camera_head=flow)
    )
    # Two stationary windows, then unequal movement counts; 2,2,1 also
    # exercises an idle piece and a partial final piece in the same batch.
    camera = torch.tensor(
        [[[0, 0, 0, 0]], [[0, 0, 0, 0]], [[1, 0, 0, 0]], [[2, 3, 4, 5]], [[6, 0, 7, 0]]]
    )
    if all_idle:
        camera.zero_()
    batch = {
        "buttons": torch.randint(0, 3, (5, 1, 4)),
        "camera": camera,
        "camera_deg": torch.randn(5, 1, 4, 2),
    }
    buttons = torch.randn(5, 1, 4, 3, requires_grad=True)
    shape = (5, 1, 8) if head == "flow" else (5, 1, 4, N_BINS**2 if head == "joint" else 2 * N_BINS)
    output = torch.randn(shape, requires_grad=True)
    if head == "flow":
        # Control the noise and time per example so this tests normalization,
        # not the different ordering of RNG draws across micro-batches.
        def fixed_noise(shape: tuple[int, ...], **kw: Any) -> torch.Tensor:
            return torch.zeros(shape, device=kw["device"])

        def fixed_times(n: int, **kw: Any) -> torch.Tensor:
            return torch.full((n,), 0.5, device=kw["device"])

        monkeypatch.setattr(torch, "randn", fixed_noise)
        monkeypatch.setattr(torch, "rand", fixed_times)
    parameters = [buttons, output, *flow.parameters()] if head == "flow" else [buttons, output]
    full = bc_terms(policy, buttons, output, batch, lookup)
    full_grad = torch.autograd.grad(full["loss"], parameters, allow_unused=True)
    counts = BCCounts.from_batch(batch, lookup)
    pieces: list[dict[str, torch.Tensor]] = []
    for start in range(0, 5, micro_batch):
        part = slice(start, start + micro_batch)
        pieces.append(
            bc_terms(
                policy,
                buttons[part],
                output[part],
                {k: v[part] for k, v in batch.items()},
                lookup,
                counts=counts,
            )
        )
    summed = {k: torch.stack([p[k] for p in pieces]).sum() for k in full}
    split_grad = torch.autograd.grad(summed["loss"], parameters, allow_unused=True)
    for name in full:
        torch.testing.assert_close(summed[name], full[name], rtol=1e-6, atol=1e-6)
    # allow_unused=True returns None for unused flow parameters on idle batches.
    optional_full = cast("tuple[torch.Tensor | None, ...]", full_grad)
    optional_split = cast("tuple[torch.Tensor | None, ...]", split_grad)
    for expected, actual in zip(optional_full, optional_split, strict=True):
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    if all_idle:
        assert summed["camera_loss"].item() == 0.0
    assert torch.isfinite(summed["loss"])


@pytest.mark.parametrize("entrypoint", ["train", "overfit"])
def test_training_callers_use_full_batch_counts(
    entrypoint: str,
    tmp_path: Path,
    lookup: CameraLookup,
    monkeypatch: pytest.MonkeyPatch,
):
    """Run the actual update loops; catch missing counts or a second outer weight."""
    from mcgnn.stages import overfit, train

    source = tmp_path / "extract"
    write_shards(source, n_clips=7, n_shards=1)
    data = train.load([(source, source)])
    for i, (start, steps) in enumerate(zip(data.clip_start, data.clip_steps, strict=True)):
        data.camera[0][start : start + steps] = 0
        data.camera[0][start : start + steps, : i % 5] = i + 1

    def load_data(*_args: Any, **_kwargs: Any) -> train.Shards:
        return data

    def build_lookup(_device: torch.device) -> CameraLookup:
        return lookup

    def fixed_metrics(*_args: Any, **_kwargs: Any) -> dict[str, float]:
        return {"loss": 1.0}

    def no_autocast(*_args: Any, **_kwargs: Any) -> nullcontext[None]:
        return nullcontext()

    monkeypatch.setattr(train, "load", load_data)
    monkeypatch.setattr(overfit, "load", load_data)
    monkeypatch.setattr(CameraLookup, "build", build_lookup)
    # Validation and bf16 rounding are separate from the update comparison.
    monkeypatch.setattr(train, "_evaluate", fixed_metrics)
    monkeypatch.setattr(torch, "autocast", no_autocast)

    def small_policy(cfg: PolicyConfig) -> Policy:
        return Policy(
            replace(
                cfg,
                d_model=16,
                heads=2,
                router_layers=1,
                temporal_layers=1,
                dropout=0.0,
            )
        )

    monkeypatch.setattr(train, "Policy", small_policy)
    monkeypatch.setattr(overfit, "Policy", small_policy)
    cfg = TrainConfig(
        epochs=1,
        batch_size=5,
        micro_batch=5,
        window_steps=2,
        camera_head="factorised",
    )
    cpu = torch.device("cpu")
    if entrypoint == "train":
        states: list[dict[str, Any]] = []
        for size in (5, 2):
            out = tmp_path / f"train-{size}"
            train.run(replace(cfg, micro_batch=size), [(source, source)], out, cpu)
            states.append(torch.load(out / "work" / "state.pt", weights_only=False))
        assert states[0]["history"][0]["train_loss"] == pytest.approx(
            states[1]["history"][0]["train_loss"],
            abs=1e-6,
        )
        # Adam's first moment exposes the actual accumulated gradients, even
        # where its normalized weight update would hide a scaling error.
        for key, state in states[0]["opt"]["state"].items():
            torch.testing.assert_close(
                state["exp_avg"],
                states[1]["opt"]["state"][key]["exp_avg"],
                rtol=1e-4,
                atol=1e-7,
            )
    else:
        graphs = _graphs(tmp_path, data.clip_ids, unannotated="")
        histories = [
            overfit.overfit(
                replace(cfg, micro_batch=size),
                [(source, source)],
                graphs,
                cpu,
                steps=2,
                windows=5,
            )["history"]
            for size in (5, 2)
        ]
        np.testing.assert_allclose(
            [[r[k] for k in ("loss", "button_nll", "camera_loss")] for r in histories[0]],
            [[r[k] for k in ("loss", "button_nll", "camera_loss")] for r in histories[1]],
            rtol=0,
            atol=1e-4,
        )
