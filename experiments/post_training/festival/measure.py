# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a pinned transfer panel on one eight-H100 host with a local Snowball server."""

import argparse
import asyncio
import io
import json
import logging
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel
from rolloutengine.models import Model, ModelRequest, ModelTurn
from taskcompendium.models import TaskSpec

from experiments.post_training.rl_presets import STOP_TOKEN_IDS

from .panel import Observation, compare, evaluate, panel

ARCHIVE_SHA256 = "d14739ce5ec3d21a134dec49be5c64d629a93d144edabf2c17ea3b28b7abcec2"
CONTEXT = 24576
MAX_COMPLETION = 4096
# The checkpoint config names EOS alone. The chat template terminates tool
# requests with EOT, so both IDs must stop generation before tool dispatch.
SAMPLING = {
    "temperature": 0,
    "stop_token_ids": list(STOP_TOKEN_IDS),
    "chat_template_kwargs": {"enable_thinking": False},
}
SETTINGS = {
    "archive_sha256": ARCHIVE_SHA256,
    "sampling": SAMPLING,
    "max_tokens": MAX_COMPLETION,
    "context": CONTEXT,
}
ENGINE = VllmEngineConfig(
    launcher=VllmLauncherType.CUDA,
    source=VllmSource.MARIN_FORK,
    max_num_seqs=64,
    extra_args=(
        "--data-parallel-size",
        "8",
        "--enable-expert-parallel",
        "--reasoning-parser",
        "grug",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--generation-config",
        "vllm",
    ),
)


def frozen_panel(archive: bytes) -> dict[str, list[TaskSpec]]:
    """Load the exact population and case order frozen before model inference."""
    if sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Festival archive digest mismatch")
    with TemporaryDirectory() as directory, ZipFile(io.BytesIO(archive)) as corpus:
        corpus.extractall(directory)
        source = Path(directory) / "v3"
        groups = panel(source / "parquet", 40, 17)
        if json.loads((source / "panel.json").read_text()) != {
            name: [task.id for task in tasks] for name, tasks in groups.items()
        }:
            raise ValueError("Frozen panel membership or order changed")
        return groups


async def measure(groups: dict[str, list[TaskSpec]], model: Model) -> list[Observation]:
    """Limit concurrent episodes and keep each episode's application state private."""
    slots = asyncio.Semaphore(24)

    async def attempt(name: str, task: TaskSpec) -> Observation:
        async with slots:
            (result,) = [row async for row in evaluate({name: [task]}, model)]
            return result

    async with asyncio.TaskGroup() as batch:
        runs = [batch.create_task(attempt(name, task)) for name, tasks in groups.items() for task in tasks]
    return [run.result() for run in runs]


async def score(groups: dict[str, list[TaskSpec]], base_url: str, model: str) -> tuple[list[Observation], Counter[str]]:
    counts = Counter[str]()
    async with AsyncOpenAI(base_url=base_url, api_key="local", max_retries=0) as client:
        policy = ChatModel(client, model, MAX_COMPLETION, SAMPLING, CONTEXT)

        async def counted(request: ModelRequest) -> ModelTurn:
            response = await policy(request)
            counts["turns"] += 1
            counts["calls"] += len(response.message.get("tool_calls", ()))
            if response.usage:
                counts["output_tokens"] += response.usage.completion_tokens
            return response

        return await measure(groups, counted), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=StoragePath, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", type=StoragePath, required=True)
    parser.add_argument("--baseline", type=StoragePath)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    if args.output.exists():
        raise FileExistsError(args.output)
    groups = frozen_panel(args.archive.read_bytes())
    prior = None
    if args.baseline:
        saved = json.loads(args.baseline.read_text())
        if any(saved.get(key) != value for key, value in SETTINGS.items()):
            raise ValueError("Baseline archive or decoding settings differ")
        prior = [Observation(**row) for row in saved["observations"]]
        compare(groups, prior, prior)
    config = ServedModelConfig(weights=args.weights, api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT)
    with local_inference(config, ENGINE, num_chips=8) as session:
        endpoint = session.model.endpoint
        rows, counts = asyncio.run(score(groups, endpoint.base_url, endpoint.model))
    scores = compare(groups, rows if prior is None else prior, rows)
    summary = {
        name: {"passes": result.candidate_passes, "cases": result.cases} if prior is None else asdict(result)
        for name, result in scores.items()
    }
    report = {
        "weights": args.weights,
        **SETTINGS,
        "usage": counts,
        "summary": summary,
        "stops": Counter(row.stop_reason for row in rows),
        "observations": [asdict(row) for row in rows],
    }
    args.output.write_text(json.dumps(report, sort_keys=True))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
