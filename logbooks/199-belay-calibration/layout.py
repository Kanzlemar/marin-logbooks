# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Score 65K layout transfer separately from synchronous local save/restore."""

import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

from .score import DEVICES, NAMES, TOKENS, measurements, read_jsonl


def layout_checks(attempts: Path, logs: Path):
    pilots = measurements(attempts, logs, "pilot")
    for row in read_jsonl(attempts):
        job = row["job_id"]
        if row["state"] != "TASK_STATE_SUCCEEDED" or not any(f"-{p}-" in job for p in ("ep4", "ep2")):
            continue
        assert row["exit_code"] == 0 and row["cluster"] == "cw-us-east-08a" and row["task_id"] == job + "/0"
        key = f"{row['task_id']}:{row['attempt_id']}"
        events = [json.loads(x["data"].split("BELAY199 ", 1)[1]) for x in read_jsonl(logs) if x["key"] == key]
        start, ready, io, end = events[0], events[1], events[20], events[-1]
        assert [e["event"] for e in (start, ready, io, end)] == ["start", "ready", "roundtrip", "complete"]
        recipe, layout = start["recipe"], start["split"]
        assert recipe in NAMES and layout in ("ep4", "ep2") and f"bc199-{recipe}-65536-{layout}-" in job
        assert (
            start["seed"] == 101 and start["length"] == 65536 and start["tokens"] == TOKENS and start["gpus"] == DEVICES
        )
        assert end["updates"] == 37 and io["step"] == 18 and io["save"] > 0 and io["load"] > 0
        steps = [x for x in events if x["event"] == "step"]
        assert len(events) == 41 and [x["index"] for x in steps] == list(range(37))
        assert all(math.isfinite(x["loss"]) and 0 < x["seconds"] < 1800 for x in steps)
        steady = statistics.median(x["seconds"] for x in steps[5:])
        assert math.isclose(steady, end["median"]) and math.isclose(sum(x["seconds"] for x in steps), end["total"])
        ref = pilots[recipe, 65536]
        assert ref.forward == ready["forward"]
        total = (datetime.fromisoformat(row["finished_at"]) - datetime.fromisoformat(row["started_at"])).total_seconds()
        assert total > io["save"] + io["load"] + io["verify_cleanup"] + end["total"]
        yield job, dict(
            recipe=recipe,
            layout=layout,
            pilot=ref.median,
            observed=steady,
            error=ref.median / steady - 1,
            save=io["save"],
            load=io["load"],
            verification=io["verify_cleanup"],
            seconds=total,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    results = dict(layout_checks(args.attempts, args.logs))
    for name, result in sorted(results.items()):
        print(name, result)
    assert {(x["recipe"], x["layout"]) for x in results.values()} == {(r, p) for r in NAMES for p in ("ep4", "ep2")}
