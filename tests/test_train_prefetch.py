"""Producer failures and consumer cancellation must not strand the training loader."""

from __future__ import annotations

import queue
import threading
import traceback
from contextlib import closing
from typing import TYPE_CHECKING, Any, cast

import pytest

from mcgnn.stages import train

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

Loader = tuple[list[threading.Thread], threading.Event]


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> Iterator[Loader]:
    queues: list[queue.Queue[Any]] = []
    workers: list[threading.Thread] = []
    full_put = threading.Event()
    real_thread = threading.Thread

    class ObservedQueue(queue.Queue[Any]):
        def __init__(self, maxsize: int = 0) -> None:
            super().__init__(maxsize=maxsize)
            queues.append(self)

        def get(self, block: bool = True, timeout: float | None = None) -> Any:
            # Make a regressed consumer fail within a second instead of
            # hanging the test suite forever after a producer error.
            return super().get(block=block, timeout=1.0 if block and timeout is None else timeout)

        def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
            if self.full():
                full_put.set()
            return super().put(item, block=block, timeout=timeout)

    def thread(*args: Any, **kwargs: Any) -> threading.Thread:
        worker = real_thread(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(train.queue, "Queue", ObservedQueue)
    monkeypatch.setattr(train.threading, "Thread", thread)
    yield workers, full_put
    # Even a regression gets cleaned up: test plans are finite, so unblocking
    # each pending put lets the daemon finish without leaking into other tests.
    for worker in workers:
        for _ in range(20):
            if not worker.is_alive():
                break
            for ready in queues:
                while not ready.empty():
                    ready.get_nowait()
            worker.join(timeout=0.1)


def _batches(n: int) -> Generator[dict[str, Any], None, None]:
    return train._prefetch(  # pyright: ignore[reportPrivateUsage]
        [(i, 0) for i in range(n)], cast("train.Shards", None), 1
    )


def _gather_index(_data: Any, i: int, *_args: Any) -> dict[str, int]:
    return {"index": i}


@pytest.mark.parametrize("size", [0, 5])
def test_prefetch_preserves_order_and_finishes(
    size: int, loader: Loader, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(train, "_gather", _gather_index)
    with closing(_batches(size)) as batches:
        assert [b["index"] for b in batches] == list(range(size))
    assert all(not t.is_alive() for t in loader[0])


@pytest.mark.parametrize("error_type", [ValueError, SystemExit])
def test_prefetch_raises_producer_error_after_earlier_batches(
    error_type: type[BaseException], loader: Loader, monkeypatch: pytest.MonkeyPatch
):
    failure = error_type("bad synthetic batch")

    def gather(_data: Any, i: int, *_args: Any) -> dict[str, int]:
        if i == 1:
            raise failure
        return {"index": i}

    monkeypatch.setattr(train, "_gather", gather)
    with closing(_batches(3)) as batches:
        assert next(batches) == {"index": 0}
        with pytest.raises(error_type, match="bad synthetic batch") as caught:
            next(batches)
    assert caught.value is failure
    assert "gather" in [frame.name for frame in traceback.extract_tb(caught.tb)]
    assert all(not t.is_alive() for t in loader[0])


@pytest.mark.parametrize("consumer_error", [False, True])
def test_prefetch_close_releases_a_producer_with_a_full_queue(
    consumer_error: bool, loader: Loader, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(train, "_gather", _gather_index)
    workers, full_put = loader

    def consume() -> None:
        with closing(_batches(8)) as batches:
            assert next(batches) == {"index": 0}
            assert full_put.wait(timeout=1.0)
            if consumer_error:
                raise RuntimeError("consumer stopped")

    if consumer_error:
        with pytest.raises(RuntimeError, match="consumer stopped"):
            consume()
    else:
        consume()
    assert all(not t.is_alive() for t in workers)
