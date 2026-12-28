# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify terminal holds written during the P1b policy handoff."""

import argparse
import asyncio
import json
from collections import Counter
from datetime import datetime

from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key
from taskforge.effects.events import StageCompleted
from taskforge.effects.log import JsonlSink
from taskforge.model.workpiece import Terminal
from taskforge.report import reason_class

MARKERS = ("cancelled", "canceled", "terminated", "killed", "disconnected", "unavailable")
WAVES = ("science", "grounded-first", "facts")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--after", required=True, type=datetime.fromisoformat)
    parser.add_argument("--before", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    root = StoragePath(args.root)
    reports = []
    for wave in WAVES:
        for manifest in (root / f"p1/driver-inputs/chat/{wave}-chat-*/sample.json").glob():
            cohort = manifest.parent.name
            for row in json.loads(manifest.read_text())["sample"]:
                proposal = row["proposal"]
                key = input_key(proposal)
                folder = root / "p1/chat-v1" / cohort / str(key)
                status = folder / "status.json"
                if not status.exists() or json.loads(status.read_text()).get("terminal") != Terminal.HELD:
                    continue
                stream = await JsonlSink(str(folder / "events.jsonl")).read()
                for record in reversed(stream):
                    if isinstance(record.event, StageCompleted) and record.event.terminal is Terminal.HELD:
                        break
                else:
                    raise ValueError(f"Held task has no terminal event: {folder}")
                if not args.after.timestamp() <= record.wall_time <= args.before.timestamp():
                    continue
                path = folder / "workpiece.json"
                task = WORKPIECE.validate_json(path.read_bytes())
                reasons = getattr(task.decisions[-1], "reasons", ()) if task.decisions else ()
                kinds = [reason_class(reason) for reason in reasons]
                reports.append(
                    {
                        "family": key.parts[0],
                        "proposal": proposal,
                        "workpiece": str(path),
                        "cohort": cohort,
                        "has_submission": task.submission is not None,
                        "time": record.wall_time,
                        "kinds": [
                            kind if kind in {"Restart", "Hold", "false_accept", "false_reject"} else "other"
                            for kind in kinds
                        ],
                        "markers": [marker for marker in MARKERS if any(marker in reason.lower() for reason in reasons)],
                    }
                )
    (root / "p1/policy-transition/interrupted.json").write_text(json.dumps(reports, sort_keys=True, indent=2))
    summary = Counter(
        (row["family"], row["has_submission"], ",".join(row["kinds"]), ",".join(row["markers"])) for row in reports
    )
    print("P1_POLICY_INTERRUPTION", json.dumps([[*key, count] for key, count in summary.items()]), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
