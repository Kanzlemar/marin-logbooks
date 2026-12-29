# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the one budget-adjusted repair and stage its held-out comparisons."""

import json
import sys
from tempfile import TemporaryDirectory

from p1_math_oracle_screen import prepare, read, stage
from rigging.filesystem.storage_path import StoragePath

original, runs, references = (StoragePath(path) for path in sys.argv[1:])
(repair,) = read(runs / "repair-results.json")
(entry,) = [row for row in read(original) if row["workpiece"] == repair["original_workpiece"]]
with TemporaryDirectory() as directory:
    subset = StoragePath(directory) / "single.json"
    subset.write_text(json.dumps([entry]))
    changed = stage(subset, [runs], runs)
    prepare(changed, runs / "pre-release/decon", references)
