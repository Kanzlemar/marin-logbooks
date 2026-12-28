# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the P1 midpoint and terminal counts from published workpiece receipts."""

import argparse
import json
import time
from collections import Counter

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from s3fs.utils import FileExpired

TARGETS = {"agentic": 100, "chat": 850}
RUNS = {"agentic": "agentic-v1", "chat": "chat-v1"}
TERMINAL = {"accepted", "held", "abandoned", "rejected"}


def snapshot(root, phase, previous, *, runs=None, target=None):
    if runs is None:
        runs = root / "p1" / RUNS[phase]
    fs, _ = filesystem_for(str(runs))
    fs.invalidate_cache()
    for path in (runs / "*/*/*/status.json").glob():
        key = str(path)
        if key in previous:
            continue
        try:
            status = json.loads(path.read_text())
        except (FileNotFoundError, FileExpired):
            # A concurrent checkpoint can atomically replace the object during this read.
            continue
        terminal = status.get("terminal")
        if terminal in TERMINAL:
            band = (status.get("difficulty") or {}).get("band", "UNMEASURED")
            previous[key] = terminal, band
    outcomes = Counter(outcome for outcome, _ in previous.values())
    bins = Counter(band for _, band in previous.values())
    accepted = Counter(band for outcome, band in previous.values() if outcome == "accepted")
    return {
        "phase": phase,
        "target": TARGETS[phase] if target is None else target,
        "terminal_seen": len(previous),
        "outcomes": dict(outcomes),
        "difficulty": dict(bins),
        "accepted_difficulty": dict(accepted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = StoragePath(args.root)
    previous = {phase: {} for phase in TARGETS}
    published = {
        (phase, stage)
        for phase in TARGETS
        for stage in ("midpoint", "end")
        if (root / "p1" / "monitor" / f"{phase}-{stage}.json").exists()
    }
    while len(published) != 2 * len(TARGETS):
        for phase, target in TARGETS.items():
            if (phase, "end") in published:
                continue
            counts = snapshot(root, phase, previous[phase])
            print("P1_WATCH_PROGRESS", json.dumps(counts, sort_keys=True), flush=True)
            for stage, threshold in (("midpoint", target // 2), ("end", target)):
                if counts["terminal_seen"] >= threshold and (phase, stage) not in published:
                    path = root / "p1" / "monitor" / f"{phase}-{stage}.json"
                    path.write_text(json.dumps(counts, sort_keys=True, indent=2))
                    print(f"P1_WATCH_{stage.upper()}", phase, json.dumps(counts, sort_keys=True), flush=True)
                    published.add((phase, stage))
        if len(published) < 2 * len(TARGETS):
            time.sleep(60)


if __name__ == "__main__":
    main()
