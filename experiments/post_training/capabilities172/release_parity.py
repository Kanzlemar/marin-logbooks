# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run inside the 75a5690b release campaign workspace as a batch coordinator."""

from dataclasses import replace
from importlib import import_module

import requests
from iris.client.client import iris_ctx
from marin.evaluation.runner import EvaluationBatch
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3

from .release_meter import count_output, snapshot, window

MIDDLEWARE = ("--middleware", "experiments.evaluation.campaigns.ih172_release_meter.ReleaseMeter")


def _metrics(address: str) -> dict[str, int]:
    response = requests.get(f"{address}/metrics", timeout=60)
    response.raise_for_status()
    return snapshot(response.content)


def _probe(address: str, model: str, limit: int) -> tuple[dict, int]:
    response = requests.post(
        f"{address}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Calculate 17 times 23. Give the product as an integer."}],
            "chat_template_kwargs": {"enable_thinking": True},
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": limit,
            "return_token_ids": True,
        },
        timeout=240,
    )
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    generated = data["usage"]["completion_tokens"]
    if len(choice["token_ids"]) != generated:
        raise ValueError("Completion usage and returned token IDs differ")
    return choice, generated


def run(batch: EvaluationBatch) -> None:
    """Require identical responses and independently reconcile two isolated requests."""
    configure_coreweave_s3()
    serve = batch.model.serve
    if serve is None or tuple(serve.vllm_extra_args[-2:]) != MIDDLEWARE:
        raise ValueError("Expected the staged release observer")
    plain = replace(batch.model, serve=replace(serve, vllm_extra_args=tuple(serve.vllm_extra_args[:-2])))
    reference = []
    for index, model in enumerate((plain, batch.model)):
        config = inference_config_for_model(
            model,
            batch.accelerator,
            env_vars={},
            capability_origin=batch.capability_origin,
            api_model=batch.api_model,
            priority=batch.priority_band,
        )
        # This function belongs to the pinned campaign runtime.
        import_module("marin.inference.model_preparation").precache_inference_model(config)
        with remote_inference(config) as session:
            address = iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/")
            models = requests.get(f"{address}/v1/models", timeout=60)
            models.raise_for_status()
            name = models.json()["data"][0]["id"]
            for position, limit in enumerate((1024, 1)):
                before = _metrics(address) if index else {}
                choice, generated = _probe(address, name, limit)
                finish = choice["finish_reason"]
                if finish != ("stop" if position == 0 else "length"):
                    raise ValueError("Expected one complete and one truncated generation")
                if not index:
                    reference.append(choice)
                    continue
                if choice != reference[position]:
                    raise ValueError("Observer parity failed")
                observed = window(before, _metrics(address), {"inference_metrics": {"generation_tokens": generated}})
                if observed != count_output(choice["token_ids"], finish):
                    raise ValueError("Meter and client counts differ")
                if position == 0 and (not observed.reasoning or observed.unclosed):
                    raise ValueError("Missing complete reasoning span")
        print("IH172_PARITY verified" if index else "IH172_PARITY reference complete", flush=True)
