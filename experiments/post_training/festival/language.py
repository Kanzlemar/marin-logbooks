# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regenerate or verify a reviewed DeepSeek wording artifact on a CPU llama.cpp server."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field
from rolloutengine.harness.festival.attendance import ATTENDANCE
from rolloutengine.harness.festival.services import SERVICES

from .reference import CAPACITY, Coverage
from .transfer import cases

MODEL = "deepseek-r1-distill-qwen-7b"
WEIGHTS = "731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b"
SERVER = "http://127.0.0.1:18927"


class Generation(BaseModel):
    """Exact teacher request and response. Only text enters a task."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    key: str
    model: str
    weights: str
    request: dict
    prompt_hash: str
    text: str = Field(min_length=1)
    truncated: Literal[False]


def generations(path: Path) -> list[Generation]:
    """Check model identity, input lineage and completeness before materializing tasks."""
    keys = {"scope", *(rule.value for rule in Coverage if rule != Coverage.CASCADE)}
    keys.update(f"after_{action}" for action in CAPACITY)
    for app in (*ATTENDANCE.values(), *SERVICES.values()):
        keys.update(action.__name__ for action in app.actions)
    keys.update(case.key for case in cases())
    rows = []
    for line in path.read_text().splitlines():
        row = Generation.model_validate_json(line)
        expected = hashlib.sha256(row.request["prompt"].encode()).hexdigest()
        if row.weights != WEIGHTS or row.model != MODEL or row.prompt_hash != expected:
            raise ValueError(f"Generation mismatch for {row.key}")
        if row.key not in keys or not row.text.strip() or row.text in row.request["prompt"]:
            raise ValueError(f"Unexpected, duplicated, empty or echoed generation for {row.key}")
        keys.remove(row.key)
        rows.append(row)
    if keys:
        raise ValueError(f"Missing generations: {keys}")
    return rows


def regenerate(row: Generation) -> Generation:
    """Generate a new candidate for review, retaining the original sampling settings."""
    result = httpx.post(f"{SERVER}/completion", json=row.request, timeout=450)
    result.raise_for_status()
    data = result.json()
    if data["model"] != MODEL or data["truncated"] or data["stop_type"] == "limit":
        raise ValueError(f"Unexpected response for {row.key}")
    return row.model_copy(update={"text": data["content"].strip()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("language", type=Path)
    parser.add_argument("candidates", type=Path)
    args = parser.parse_args()
    with args.candidates.open("x") as output, ThreadPoolExecutor(4) as workers:
        for result in workers.map(regenerate, generations(args.language)):
            print(result.model_dump_json(), file=output, flush=True)


if __name__ == "__main__":
    main()
