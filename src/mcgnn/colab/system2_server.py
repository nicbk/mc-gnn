r"""Qwen on the Colab runtime: Modal's ``system2_tick``, as a server on this machine.

Runs in the vLLM environment (``ColabPaths.vllm_venv``), with this repository's
``src`` on ``PYTHONPATH``:

    python -m mcgnn.colab.system2_server --weights DIR --decoding instruct \
        --port 6100 --authkey-file KEY --ready-file READY --gpu-share 0.55

It loads the engine Modal's container loads (``graphs.vllm_engine.VllmEngine``:
the pinned snapshot, the decoding, JSON answers, vLLM's default attention
backend) with ``--gpu-share`` of the GPU, so the simulator side's encoder and
policy fit beside it. Then it writes ``--ready-file`` and answers one client
(the evaluation script, ``stages.evaluate._LocalSystem2``) until it
disconnects, each request a tick's plain data and each reply what Modal's
returns: ``graphs.live.serve``'s answers and graph-code fingerprint, and
``container_seconds`` (this server's uptime, the runner's measure of Qwen's
time). A failure is sent back as ``{"error": traceback}`` instead of a reply,
so the evaluation stops with the cause.

The connection is ``multiprocessing.connection`` on localhost with a key only
the runner holds; nothing listens beyond this machine.
"""

from __future__ import annotations

import argparse
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


def serve_forever(
    engine: Any,
    address: tuple[str, int],
    authkey: bytes,
    ready_file: Path | None = None,
    serve: Callable[[Any, list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> int:
    """Answer one client's ticks until it disconnects; returns how many requests it sent.

    ``serve``: the tick function, ``graphs.live.serve`` unless given (tests).
    """
    if serve is None:
        from mcgnn.graphs.live import serve
    started = time.time()
    requests = 0
    with Listener(address, authkey=authkey) as listener:
        if ready_file is not None:
            ready_file.write_text(f"{address[0]}:{listener.address[1]}")
        with listener.accept() as connection:
            while True:
                try:
                    data = connection.recv()
                except EOFError:  # the evaluation finished (or died)
                    return requests
                requests += 1
                try:
                    reply = serve(engine, data)
                    reply["container_seconds"] = round(time.time() - started, 1)
                except Exception:
                    reply = {"error": traceback.format_exc()}
                connection.send(reply)


def main() -> None:
    """Command line (module docstring)."""
    parser = argparse.ArgumentParser(description="Qwen's System 2 tick on this machine.")
    parser.add_argument("--weights", required=True, help="the pinned Qwen snapshot")
    parser.add_argument("--decoding", required=True, help="a vllm_engine.DECODINGS key")
    parser.add_argument("--port", type=int, default=0, help="0: any free port")
    parser.add_argument("--authkey-file", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--gpu-share", type=float, required=True)
    args = parser.parse_args()

    from mcgnn.graphs.vllm_engine import VllmEngine

    started = time.time()
    engine = VllmEngine(args.weights, decoding=args.decoding, gpu_memory_utilization=args.gpu_share)
    print("LOADED", round(time.time() - started, 1), "s", flush=True)
    served = serve_forever(
        engine, ("127.0.0.1", args.port), args.authkey_file.read_bytes(), args.ready_file
    )
    print("SERVED", served, "requests", flush=True)


if __name__ == "__main__":
    main()
