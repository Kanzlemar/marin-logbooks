# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read pinned TaskSpec metadata from Available Atlas training sources."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

IMAGE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
COLUMNS = ("task_spec", "task_json", "lowered_task_spec")


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    status: str
    is_benchmark: bool
    intended_use: str
    final_tasks_uri: str
    final_tasks_sha256: str
    data_restriction: str
    dataset_revision: str
    task_count: int

    @property
    def trainable(self) -> bool:
        return self.status == "Available" and not self.is_benchmark and self.intended_use == "train"


def task_rows(uri: str, *, full_task: bool = False) -> Iterator[dict]:
    """Read bounded Atlas projections; a single task column can contain large file bundles."""
    filesystem, key = filesystem_for(uri)
    with filesystem.open(key, "rb", block_size=2**20, cache_type="none") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        names = parquet.schema_arrow.names
        wanted = (*COLUMNS, "task_id", "prompt", "metadata_json", "grader_config_json", "env_digest")
        for index in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(index)
            sizes = {
                group.column(i).path_in_schema: group.column(i).total_uncompressed_size for i in range(group.num_columns)
            }
            columns = [
                field
                for field in wanted
                if field in names and (sizes.get(field, 2**30) <= 128 * 2**20 or (full_task and field in COLUMNS))
            ]
            name = next((field for field in COLUMNS if field in columns), None)
            for batch in parquet.iter_batches(batch_size=1, row_groups=[index], columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    data = row.get(name) or {}
                    document = json.loads(data) if isinstance(data, (str, bytes)) else data
                    task = document.get("task", document)
                    meta = row.get("metadata_json") or {}
                    grader = row.get("grader_config_json") or {}
                    task.pop("resources", None)
                    task["_atlas"] = {
                        "metadata": json.loads(meta) if isinstance(meta, str) else meta,
                        "grader": json.loads(grader) if isinstance(grader, str) else grader,
                        "image": row.get("env_digest"),
                        "prompt": row.get("prompt"),
                    }
                    if not task.get("id"):
                        task["id"] = row.get("task_id")
                    yield task


def pinned_image(task: dict) -> str | None:
    atlas = task.get("_atlas") or {}
    metadata = atlas.get("metadata") or {}
    images = (
        (task.get("environment_requirements") or {}).get("docker_image"),
        atlas.get("image"),
        metadata.get("docker_image"),
        metadata.get("image"),
    )
    return next((image for image in images if isinstance(image, str) and IMAGE.fullmatch(image)), None)


def prompt_text(task: dict) -> str:
    events = (task.get("context") or {}).get("events") or ()
    return (
        "\n".join(
            event["content"] for event in events if event.get("role") == "user" and isinstance(event.get("content"), str)
        )
        or (task.get("_atlas") or {}).get("prompt")
        or ""
    )
