# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sys
from collections import Counter

from p0_compare_judges import SERVED, TARGET, validation_controls, workpieces
from rigging.filesystem.storage_path import StoragePath


async def main():
    root = StoragePath(sys.argv[1])
    runs = root / "p0/chat-v1"
    folders = tuple(workpieces(root / "p0/driver-inputs/chat", runs))
    rows = {}
    families = Counter()
    async for key, identity, _, _, sequence, result in validation_controls(folders):
        if key in rows:
            continue
        rows[key] = {
            "id": identity,
            "event_sequence": sequence,
            "grade_status": result.status,
            "reward": result.reward,
            "response_model": (result.detail or {}).get("response_model"),
        }
        families[identity.split("/", 1)[0]] += 1
        if len(rows) >= TARGET:
            break
    (runs / "judge-served-observations.json").write_text(json.dumps({"model": SERVED, "controls": rows}, sort_keys=True))
    print("P0_SERVED_JUDGE_OBSERVATIONS", json.dumps({"controls": len(rows), "families": families}, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
