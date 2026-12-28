# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage compatible Taskforge cohort rows and record Atlas converter rejections."""

import argparse
import json
from collections import Counter

from export import TASK_SPEC_COLUMN, records, write_release_rows
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.taskforge import canonical_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--retry-missing-oracles", type=StoragePath, help="Screen only prior missing-golden rows")
    parser.add_argument("--promote-oracles", action="store_true", help="Promote verified passing control replies")
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    context = ConversionContext(inputs={}, grader_environment=None)
    selected = None
    if args.retry_missing_oracles is not None:
        prior_rejections = json.loads(args.retry_missing_oracles.read_text())["rejected"]
        selected = {path for path, item in prior_rejections.items() if item["reason"] == "missing_golden_control"}
    cohorts = []
    rejected = {}
    oracle_counts = Counter()
    seen = set()
    for entry in index["cohorts"]:
        name = "-".join(entry[key] for key in ("family", "mode", "author"))
        stage = []
        for row in records(entry["index"], promote_oracle=args.promote_oracles or selected is not None, only=selected):
            if row["workpiece"] in seen:
                raise ValueError("A workpiece appears in multiple staged cohorts")
            seen.add(row["workpiece"])
            task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
            result = canonical_task(RawRow(task.id, task.source, row), context)
            if isinstance(result, ImportRejection):
                rejected[row["workpiece"]] = {"reason": result.reason, "kind": result.kind}
            else:
                labels = result.task.labels
                oracle_counts["promoted"] += "taskforge.oracle_provenance" in labels
                oracle_counts["absent"] += labels.get("oracle_absent") == "true"
                stage.append({**row, TASK_SPEC_COLUMN: result.task.model_dump_json()})
        if stage:
            path = args.output / name / "tasks.parquet"
            count = write_release_rows(iter(stage), str(path))
            cohorts.append({"name": name, "rows": count, "parquet": str(path)})
    counts = Counter(item["reason"] for item in rejected.values())
    staged = sum(entry["rows"] for entry in cohorts)
    if selected is not None and seen != selected:
        raise ValueError("The staged index does not cover the requested missing-oracle rows")
    expected = len(selected) if selected is not None else sum(entry["rows"] for entry in index["cohorts"])
    if staged + len(rejected) != expected:
        raise ValueError("Converter screening did not cover every indexed row")
    receipt = {
        "rows": staged,
        "l1": index["l1"],
        "cohorts": cohorts,
        "rejected": rejected,
        "reasons": counts,
        "oracle": oracle_counts,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2))
    print("P1_CONVERTER_STAGING", staged, len(cohorts), dict(counts), index["l1"], dict(oracle_counts), flush=True)


if __name__ == "__main__":
    main()
