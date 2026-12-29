# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Validate Finelog JSONL, price holdouts, and check actuals against a frozen forecast."""

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from experiments.belay_training_costs.inputs import load_runs
from experiments.belay_training_costs.stage_costs import ContextPilot, forward_flops_per_token

NAMES = {"aug": "lc1-h235-d1024", "s7n": "s7n-d1024"}
LENGTHS = (4096, 16384, 65536, 262144)
TOKENS = 1_048_576
DEVICES = 4
STEPS = {"pilot": 37, "a": 128, "b": 128}


@dataclass(frozen=True)
class Measurement:
    job: str
    seconds: float
    median: float
    forward: float


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def measurements(attempts: Path, logs: Path, split: str):
    events = {}
    for row in read_jsonl(logs):
        if "BELAY199 " not in row["data"]:
            continue
        event = json.loads(row["data"].split("BELAY199 ", 1)[1])
        events.setdefault(row["key"], []).append(event)
    measured = {}
    for row in read_jsonl(attempts):
        job = row["job_id"]
        if row["state"] != "TASK_STATE_SUCCEEDED" or f"-{split}-" not in job:
            continue
        assert row["exit_code"] == 0 and row["cluster"] == "cw-us-east-08a"
        assert row["task_id"] == job + "/0"
        seconds = (
            datetime.fromisoformat(row["finished_at"]) - datetime.fromisoformat(row["started_at"])
        ).total_seconds()
        # Each preempted attempt starts its own step sequence at zero.
        records = events[f"{row['task_id']}:{row['attempt_id']}"]
        (start,) = [r for r in records if r["event"] == "start"]
        (ready,) = [r for r in records if r["event"] == "ready"]
        (done,) = [r for r in records if r["event"] == "complete"]
        steps = sorted((r for r in records if r["event"] == "step"), key=lambda r: r["index"])
        n = STEPS[split]
        assert [r["index"] for r in steps] == list(range(n))
        assert start["split"] == split and start["tokens"] == TOKENS and start["gpus"] == DEVICES
        assert start["seed"] == {"pilot": 101, "a": 102, "b": 103}[split]
        assert done["updates"] == n and all(math.isfinite(r["loss"]) for r in steps)
        times = [r["seconds"] for r in steps]
        assert min(times) > 0 and seconds >= sum(times) and math.isclose(done["total"], sum(times))
        assert math.isclose(done["median"], statistics.median(times[5:]))
        cell = (start["recipe"], start["length"])
        assert cell not in measured and f"bc199-{cell[0]}-{cell[1]}-{split}-" in job
        measured[cell] = Measurement(job, seconds, done["median"], ready["forward"])
    return measured


def forecast(cells):
    runs = load_runs()
    predictions = []
    pilots = []
    for recipe, name in NAMES.items():
        model = runs[name]
        for length in LENGTHS:
            row = cells[recipe, length]
            assert row.forward == forward_flops_per_token(model, length)
            flat = cells[recipe, 4096].median * row.forward / model.logged_forward_flops
            overhead = max(0.0, row.seconds - STEPS["pilot"] * row.median)
            pilot = ContextPilot(
                name, length, "GB200", DEVICES, "EP4 CP1 bf16 synchronized synthetic", TOKENS, row.median, overhead, 1
            )
            if length > 4096:
                pilots.append(asdict(pilot))
            full = pilot.hours(TOKENS * STEPS["a"])
            predictions.append(
                dict(
                    recipe=recipe,
                    length=length,
                    source=row.job,
                    steady=pilot.step_seconds,
                    analytic=flat,
                    launch=overhead,
                    raw_hours=flat * 128 * DEVICES / 3600,
                    analytic_hours=(flat * 128 + overhead) * DEVICES / 3600,
                    pilot_hours=full,
                )
            )
    return predictions, pilots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=STEPS)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cells = measurements(args.attempts, args.logs, args.split)
    for key, row in cells.items():
        print(key, row)
    target = args.directory / "forecast.json"
    if args.split == "pilot":
        predictions, pilots = forecast(cells)
        args.directory.mkdir(exist_ok=True)
        for path, data in [(target, predictions), (args.directory / "pilots.json", pilots)]:
            with path.open("x") as out:
                json.dump(data, out, indent=2)
        return
    for pred in json.loads(target.read_text()):
        cell = cells[pred["recipe"], pred["length"]]
        actual = cell.seconds * DEVICES / 3600
        print(
            cell.job,
            actual,
            {k: pred[k] / actual - 1 for k in ("raw_hours", "analytic_hours", "pilot_hours")},
            "steady errors",
            pred["analytic"] / cell.median - 1,
            pred["steady"] / cell.median - 1,
        )


if __name__ == "__main__":
    main()
