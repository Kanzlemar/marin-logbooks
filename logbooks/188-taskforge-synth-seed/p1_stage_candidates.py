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
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    context = ConversionContext(inputs={}, grader_environment=None)
    cohorts = []
    rejected = {}
    for entry in index["cohorts"]:
        name = "-".join(entry[key] for key in ("family", "mode", "author"))
        stage = []
        for row in records(entry["index"]):
            task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
            result = canonical_task(RawRow(task.id, task.source, row), context)
            if isinstance(result, ImportRejection):
                rejected[row["workpiece"]] = {"reason": result.reason, "kind": result.kind}
            else:
                stage.append(row)
        if stage:
            path = args.output / name / "tasks.parquet"
            count = write_release_rows(iter(stage), str(path))
            cohorts.append({"name": name, "rows": count, "parquet": str(path)})
    counts = Counter(item["reason"] for item in rejected.values())
    staged = sum(entry["rows"] for entry in cohorts)
    if staged + len(rejected) != sum(entry["rows"] for entry in index["cohorts"]):
        raise ValueError("Converter screening did not cover every indexed row")
    receipt = {"rows": staged, "l1": index["l1"], "cohorts": cohorts, "rejected": rejected, "reasons": counts}
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2))
    print("P1_CONVERTER_STAGING", staged, len(cohorts), dict(counts), index["l1"], flush=True)


if __name__ == "__main__":
    main()
