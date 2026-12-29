# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect one matched practice arm inside the pinned release environment."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib import import_module

import requests
from iris.client.client import iris_ctx
from marin.evaluation.runner import EvaluationBatch
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from .release_meter import Usage, count_output
from .release_parity import MIDDLEWARE, _metrics

PANEL_SHA = "e433717881c81403acc845264059d6553297a50e5bbf9c3336d50a0425d00863"
ITEMS = 128
CONCURRENCY = 16
MAX_TOKENS = 32768


def prompts(raw: bytes) -> list[dict]:
    """Build inputs without transmitting reference solutions to the serving cluster."""
    if hashlib.sha256(raw).hexdigest() != PANEL_SHA:
        raise ValueError("Changed practice panel")
    return [{"family": r["family"], "question": r["question"]} for r in map(json.loads, raw.splitlines())]


def request_options(item: dict, index: int) -> dict:
    """Use common per-item seeds, no model-specific decoding and the original question."""
    algebra = item["family"] == "algebra"
    suffix = r" Give your final answer in \boxed{}." if algebra else ""
    return {
        "messages": [{"role": "user", "content": item["question"] + suffix}],
        "temperature": 1.0,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": algebra},
        "max_tokens": MAX_TOKENS,
        "seed": 172000 + index,
        "return_token_ids": True,
    }


def request_hash(options: dict) -> str:
    return hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()


def write_once(path: StoragePath, record: dict) -> None:
    """Fail on a pre-existing claim or answer, including across worker restarts."""
    conditional_object(str(path)).write(json.dumps(record, sort_keys=True).encode(), expected_version=None)


def usage(response: dict) -> Usage:
    (choice,) = response["choices"]
    if choice["finish_reason"] not in {"length", "stop"}:
        raise ValueError("Unexpected termination")
    measured = count_output(choice["token_ids"], choice["finish_reason"])
    if measured.generated != response["usage"]["completion_tokens"] or not measured.generated:
        raise ValueError("Completion length mismatch")
    return measured


def verify_counts(before: dict[str, int], after: dict[str, int], counts: list[Usage]) -> dict[str, int]:
    """Reconcile every counter even when malformed boundaries prevent a reasoning claim."""
    totals = {key: sum(getattr(row, key) for row in counts) for key in asdict(counts[0])}
    for name, expected in {**totals, "native": totals["generated"]}.items():
        if after[name] - before[name] != expected:
            raise ValueError(f"Counter mismatch for {name}")
    return totals


def collect(address: str, model: str, root: StoragePath, index: int, item: dict) -> Usage:
    options = request_options(item, index)
    identity = {"index": index, "request": request_hash(options), "model": model}
    write_once(root / f"{index}.claim", identity)
    response = requests.post(
        f"{address}/v1/chat/completions", json={"model": model, **options}, timeout=1800, allow_redirects=False
    )
    response.raise_for_status()
    data = response.json()
    write_once(root / f"{index}.json", {**identity, "response": data})
    return usage(data)


def run(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Run one batch with a private, exclusive result tree and no answer retries."""
    configure_coreweave_s3()
    if [r["family"] for r in items] != ["algebra"] * ITEMS + ["gsm"] * ITEMS:
        raise ValueError("Wrong practice order or size")
    if any(set(r) != {"question", "family"} for r in items) or len({r["question"] for r in items}) != len(items):
        raise ValueError("Duplicate or unexpected practice input")
    serve = batch.model.serve
    if serve is None or tuple(serve.vllm_extra_args[-2:]) != MIDDLEWARE or batch.capability_origin is not None:
        raise ValueError("Require the direct metered server")
    root = StoragePath(destination)
    root.mkdirs()
    write_once(root / "started.json", {"job": str(iris_ctx().job_id), "model": batch.api_model})
    config = inference_config_for_model(
        batch.model,
        batch.accelerator,
        env_vars={},
        capability_origin=None,
        api_model=batch.api_model,
        priority=batch.priority_band,
    )
    import_module("marin.inference.model_preparation").precache_inference_model(config)
    with remote_inference(config) as session:
        address = iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/")
        models = requests.get(f"{address}/v1/models", timeout=60)
        models.raise_for_status()
        model = models.json()["data"][0]["id"]
        if model != batch.api_model:
            raise ValueError("Unexpected served model")
        for start in (0, ITEMS):
            before = _metrics(address)
            counts = []
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                for offset in range(start, start + ITEMS, CONCURRENCY):
                    futures = [
                        pool.submit(collect, address, model, root, i, items[i])
                        for i in range(offset, offset + CONCURRENCY)
                    ]
                    counts.extend(f.result() for f in futures)
                    print("IH172_PRACTICE completed", start + len(counts), flush=True)
            after = _metrics(address)
            if iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/") != address:
                raise ValueError("Worker changed during practice")
            totals = verify_counts(before, after, counts)
            family = items[start]["family"]
            write_once(root / f"{family}.json", {"before": before, "after": after, "totals": totals})
            print("IH172_PRACTICE verified", family, totals["generated"], flush=True)
