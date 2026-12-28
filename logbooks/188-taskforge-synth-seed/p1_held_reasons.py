# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize terminal hold reasons without reading mutable event streams."""

import argparse
import json
from collections import Counter

from p1_monitor import snapshot
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.report import reason_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runs", type=StoragePath)
    args = parser.parse_args()
    states = {}
    snapshot(args.root, "chat", states, runs=args.runs, target=100)
    reasons = Counter()
    held = []
    for uri, (state, _) in sorted(states.items()):
        if state not in (Terminal.HELD, Terminal.ABANDONED):
            continue
        path = StoragePath(uri).parent / "workpiece.json"
        workpiece = WORKPIECE.validate_json(path.read_bytes())
        if workpiece.terminal != state:
            raise ValueError("Terminal snapshot and workpiece disagree")
        decision = workpiece.decisions[-1]
        codes = tuple(sorted({reason_class(reason) for reason in getattr(decision, "reasons", ())}))
        reasons.update(codes or ("unknown",))
        held.append({"workpiece": str(path), "terminal": state, "reasons": codes})
    (args.runs / "pre-release" / "held-reasons-v1.json").write_text(
        json.dumps({"classified": len(held), "reasons": reasons, "workpieces": held}, sort_keys=True)
    )
    print("P1_WAVE_HOLD_REASONS", len(held), json.dumps(reasons, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
