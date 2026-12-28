# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test exported Snowball policies on identical, separately served transfer panels."""

import asyncio
import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import click
import pyarrow.parquet as pq
import yaml
from rigging.auth import CfAccessTokenProvider

from experiments.post_training.capabilities172 import gsm_transfer, ifeval_transfer, reviewer, stretch, study
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.hierarchy163 import edit_study

SOURCE_DIGEST = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"


@dataclass(frozen=True)
class VerifiedExport:
    """Receipt-bound serving tag and number of completed training updates."""

    tag: str
    updates: int


VERIFIED_EXPORTS = {
    "2be998f1dd3ed9fab21bebdc4a701c038a7a6ce37ed6f67b1a1e1b2c3686ade7": VerifiedExport("trace28-ratio", 32),
    "2a1096b074312c5a5164dad66f4d9ecea1482af58fc99d5694fb64da85f8fe13": VerifiedExport("trace28-layers", 32),
    "592a856ad0294df588035f988d3f91e8149abaa6c2d7e80cc12b3f95d0cc26ca": VerifiedExport("trace28-selective", 32),
    "16cef26287dd8470c5b63056f8ca317f1a4da6094da616533b0bc34218751a8f": VerifiedExport("trace28-anchor", 32),
    "5cdea075aff9f15fa9bc6f26088088e06e1ef0b79eb27137c993f97cfadca359": VerifiedExport("trace28-rate", 32),
    "356dc872d81840adaff73515256a7f2d96763c55c2714a06f60b9b2edbb60421": VerifiedExport("trace28-search", 32),
    "4075f712b13591b0a996c934f803d2ebdbdedb97c525bce54ad9b3459c3bd70a": VerifiedExport("trace28-mixed", 32),
    "59e5124dbb8c53146115305d1ef2008037ccd98e6c7c6413711ec0a022fc1a24": VerifiedExport("trace28-ledger", 48),
    "e9c8684c85f531c0641b22d86c9e76ee3add80c706bd193170af299f020f1ef7": VerifiedExport("compact27-random", 16),
    "e9cc108966c7bcd544a106e30d63617b67a1082b16f66cb186834fbd9e2ff63f": VerifiedExport("compact27-short", 16),
    "8d16f8aa35fb61bc6cff115dbc751579b7487462ad2fcf2fff24d897f29de81a": VerifiedExport("incremental-span27", 16),
    "207513252dbd348a660c6f4c4cf7cfbeafdaecaae01b12d819484c97fcf9440d": VerifiedExport("explicit-span27", 16),
    "3b174153fb38eded164667bfac228d74b7bde06d6cdbcd27e493d85aaa210c9b": VerifiedExport("reminder-span26", 16),
    "34758338be6fb668a0cd02f4b8247bd8ebaa87dac5cfc67be087add445d73de8": VerifiedExport("history-span26", 16),
}
SEED = 1722026
LONG_BUDGET = client.Budget(4096, 1024, 5120)
SHORT_BUDGET = client.Budget(1024, 1024, 2048)
LONG_VARIANTS = ("direct", "neutral", "conflict")
WORD_PROBLEMS = ("original", "single_number")
NUMERIC_INSTRUCTION = "Return just the final numeric answer. Omit explanation, units and formatting."


@dataclass(frozen=True)
class Panel:
    name: str
    budget: client.Budget
    tasks: tuple[client.Task | client.SampledTask, ...]


def _panel(name: str, budget: client.Budget, tasks: list[client.Task]) -> Panel:
    random.Random(f"{SEED}/{name}").shuffle(tasks)
    return Panel(name, budget, tuple(tasks))


def gsm_source(parquet: Path) -> list[gsm_transfer.GsmCase]:
    """Pin the raw test file and its physical row order."""
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != SOURCE_DIGEST:
        raise ValueError("GSM8K test parquet does not match the registered snapshot")
    return gsm_transfer.make_cases(pq.read_table(parquet).to_pylist())


def gsm_cases(parquet: Path) -> list[gsm_transfer.GsmCase]:
    return gsm_transfer.select_cases(gsm_source(parquet))


def gsm_panel(cases: Sequence[gsm_transfer.GsmCase]) -> Panel:
    """Cross each raw question with an explicit numeric response contract."""
    tasks = []
    settings = gsm_transfer.InferenceSettings(LONG_BUDGET.max_completion_tokens, 0.0, 1.0, True)
    for case in gsm_transfer.make_requests(cases, settings):
        for variant in WORD_PROBLEMS:
            content = case.messages[0]["content"]
            if variant == "single_number":
                content += "\n" + NUMERIC_INSTRUCTION
            tasks.append(client.Task(f"{case.case_id}/{variant}", ({"role": "user", "content": content},)))
    return _panel("gsm", LONG_BUDGET, tasks)


def instruction_cases(path: Path) -> list[ifeval_transfer.IfevalCase]:
    # Two conflicting repeat/comma constraints and a possible personal contact.
    excluded = {1627, 3718, 3198}
    return [case for case in ifeval_transfer.cases(path) if case.key not in excluded]


def panels(parquet: Path, ifeval: Path) -> list[Panel]:
    """Return frozen transfer checks in priority order."""
    review = [client.Task(f"{case.case_id}/{case.variant}", case.messages) for case in reviewer.cases(SEED)]
    longer = [
        client.Task(f"{case.case_id}/{variant}", study.messages(case, variant))
        for case in stretch.cases("heldout")
        for variant in LONG_VARIANTS
    ]
    edits = [
        client.Task(f"{split}/{trial.key}", tuple(trial.messages()))
        for split in ("heldout", "program")
        for trial in edit_study.trials(split, ("plain",))
    ]
    instructions = [client.Task(c.case_id, ({"role": "user", "content": c.prompt},)) for c in instruction_cases(ifeval)]
    return [
        _panel("review", LONG_BUDGET, review),
        gsm_panel(gsm_cases(parquet)),
        _panel("ifeval", LONG_BUDGET, instructions),
        _panel("long", LONG_BUDGET, longer),
        _panel("edits", SHORT_BUDGET, edits),
    ]


def model(receipt: Path | None) -> client.Binding:
    """Require the full exported policy and matching tokenizer for a training run."""
    if receipt is None:
        return client.Binding.released_base()
    data = receipt.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    record = json.loads(data)
    if digest in VERIFIED_EXPORTS:
        # Levanter names the final export by zero-based step, while global_step counts updates.
        export = VERIFIED_EXPORTS[digest]
        if not record["uri"].endswith(f"/hf/step-{export.updates - 1}"):
            raise ValueError("HF export step disagrees with the verified update count")
        return client.Binding(record["uri"], None, export.updates, digest, client.BASE_MODEL, client.BASE_REVISION)
    binding = client.Binding.exported(record)
    if binding.global_step != 25:
        raise ValueError("Transfer requires a full 25-update policy")
    if binding.tokenizer_uri != client.BASE_MODEL or binding.tokenizer_revision != client.BASE_REVISION:
        raise ValueError("The training receipt uses a different tokenizer")
    return binding


async def run(
    plan: list[Panel],
    binding: client.Binding,
    endpoint: str,
    directory: Path,
    workers: int,
    *,
    reasoning: client.ReasoningStorage = client.ReasoningStorage.DISCARD,
) -> None:
    """Run a bound endpoint without automatic retries or sharing histories."""
    directory.mkdir(parents=True, exist_ok=True)
    hub = yaml.safe_load(Path("lib/iris/config/marin.yaml").read_text())["dashboard_url"].rstrip("/")
    auth = CfAccessTokenProvider(hub)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        transport = client.iris_transport(session, hub, endpoint, auth.get_token)
        for panel in plan:
            output = directory / (panel.name + ".jsonl")
            rows = await client.run(
                panel.tasks, binding, panel.budget, endpoint, output, transport, workers=workers, reasoning=reasoning
            )
            violations = [
                k for k, row in rows.items() if any(v for name, v in row["flags"].items() if name.endswith("_exceeded"))
            ]
            if violations:
                raise ValueError(f"Budget violation in {panel.name}: {violations[:3]}")
            click.echo(f"{panel.name} complete {len(rows)}")


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--gsm", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--ifeval", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--endpoint", required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--preview", is_flag=True)
def main(
    directory: Path, gsm: Path, ifeval: Path, receipt: Path | None, endpoint: str, workers: int, preview: bool
) -> None:
    binding = model(receipt)
    plan = panels(gsm, ifeval)
    for panel in plan:
        click.echo(f"{panel.name} {len(panel.tasks)} {panel.budget.max_completion_tokens} tokens")
        client.load_rows(directory / (panel.name + ".jsonl"), panel.tasks, binding, panel.budget, endpoint)
    if not preview:
        asyncio.run(run(plan, binding, endpoint, directory, workers))


if __name__ == "__main__":
    main()
