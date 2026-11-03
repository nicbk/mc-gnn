"""One status line per proposal evaluation, read from the workspace's Volume (free, no compute).

An evaluation is found by the training run it reads: ``results/<key>/args.json``
names the policy's ``results/<train key>/policy.pt``. For each experiment in
``proposal.TRAINED`` it prints:

- ``DONE``: its record is written; successes per task;
- ``RUNNING``: trials finished so far (``results.jsonl``) and minutes since the
  last one finished;
- ``STALLED``: running, but no trial has finished for ``STALL_MINUTES``
  (a trial takes 3–8 minutes; 8 run at once);
- ``NOT STARTED``: no evaluation directory yet (queued for a GPU, or never
  launched).

With ``--calls <file>`` (the ``SPAWNED <name> <call id>`` lines of
``scripts/spawn_evaluations.py``) it also reports each call's state: a
``FAILED`` call is resumed by spawning it again (its finished trials are kept).

    MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... python scripts/watch_evaluations.py [--calls FILE]
"""

from __future__ import annotations

import argparse
import json
import time

import modal

from mcgnn import proposal

VOLUME = "mcgnn-data"
STALL_MINUTES = 30


def _read(volume: modal.Volume, path: str) -> bytes | None:
    try:
        return b"".join(volume.read_file(path))
    except FileNotFoundError:
        return None


def evaluation_dirs(volume: modal.Volume) -> dict[str, str]:
    """``{train key: evaluation directory}`` for every evaluation on the Volume."""
    out = {}
    for entry in volume.listdir("results"):
        args = _read(volume, f"{entry.path}/args.json")
        if args is None:
            continue
        policy = json.loads(args).get("policy_path", "")
        train_key = policy.rstrip("/").split("/")[-2] if policy else ""
        if train_key:
            out[train_key] = entry.path
    return out


def call_states(path: str) -> dict[str, str]:
    """``{experiment: state}`` of the spawned calls listed in ``path`` (the latest per name)."""
    calls = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3 and parts[0] == "SPAWNED":
                calls[parts[1]] = parts[2]
    states = {}
    for name, call_id in calls.items():
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=0)
            states[name] = "call done"
        except TimeoutError:
            states[name] = "call running"
        except Exception as error:  # any failure is what the watcher reports
            states[name] = f"call FAILED ({type(error).__name__}: {str(error)[:120]})"
    return states


def main() -> None:
    """Print one line per experiment (module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", default="")
    args = parser.parse_args()
    volume = modal.Volume.from_name(VOLUME)
    dirs = evaluation_dirs(volume)
    states = call_states(args.calls) if args.calls else {}
    now = time.time()
    for name, train_key in proposal.TRAINED.items():
        where = dirs.get(train_key)
        call = states.get(name, "")
        if where is None and name in proposal.EVALUATED:
            print(f"{name:3} DONE         on workspace {proposal.EVALUATED[name][0]}")
            continue
        if where is None:
            print(f"{name:3} NOT STARTED  {call}")
            continue
        record = _read(volume, f"{where}/record.json")
        if record is not None:
            per_task = json.loads(record)["summary"]["per_task"]
            rates = {t.split(":")[1]: f"{v['successes']}/{v['trials_scored']}"
                     for t, v in per_task.items()}  # fmt: skip
            print(f"{name:3} DONE         {rates}  {where.split('/')[-1][:12]}  {call}")
            continue
        lines = (_read(volume, f"{where}/results.jsonl") or b"").decode().splitlines()
        trials = [json.loads(line) for line in lines if line.strip()]
        kills = {}
        for t in trials:
            task = t["event_key"].split(":")[1]
            done, won = kills.get(task, (0, 0))
            kills[task] = (done + 1, won + bool(t["success"]))
        entry = next((e for e in volume.listdir(where) if e.path.endswith("results.jsonl")), None)
        idle = (now - entry.mtime) / 60 if entry is not None else float("nan")
        state = "STALLED" if trials and idle > STALL_MINUTES else "RUNNING"
        summary = {task: f"{won}/{done}" for task, (done, won) in sorted(kills.items())}
        progress = f"{len(trials)}/60 trials {summary}, last {idle:.0f} min ago"
        print(f"{name:3} {state:12} {progress}  {call}")


if __name__ == "__main__":
    main()
