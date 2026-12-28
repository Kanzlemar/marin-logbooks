# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Observe the release wheel's original token IDs without touching graded responses.

Load via vLLM --middleware in the evaluated server only. Match the numeric
snapshots from its metrics scrapes to the campaign's inference_metrics window.
"""

import gzip
import json
import logging
from dataclasses import asdict, dataclass, fields
from functools import cache, wraps
from importlib import import_module
from typing import Any

from prometheus_client import Counter
from prometheus_client.parser import text_string_to_metric_families
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Snowball v0.1 tokenizer at adc0078a19a4383bc998fcdb43867b3360baf5f3.
START_THINK = 128002
END_THINK = 128003
PREFIX = "ih172_"
NATIVE = "vllm:generation_tokens_total"
LOG_MARKER = "IH172_USAGE "
logger = logging.getLogger("vllm.ih172")


@dataclass(frozen=True)
class Usage:
    generated: int
    reasoning: int
    requests: int
    with_reasoning: int
    unclosed: int
    malformed: int
    cutoffs: int


def count_output(tokens: list[int], finish_reason: str) -> Usage:
    """Count interior tokens, charging every token of an unfinished trace."""
    thinking = False
    malformed = False
    reasoning = 0
    for token in tokens:
        if token == START_THINK:
            malformed |= thinking
            thinking = True
        elif token == END_THINK:
            malformed |= not thinking
            thinking = False
        elif thinking:
            reasoning += 1
    return Usage(
        len(tokens), reasoning, 1, int(reasoning > 0), int(thinking), int(malformed), int(finish_reason == "length")
    )


@cache
def install_meter() -> None:
    """Observe completions in the API process of the pinned 01911be34fac wheel."""
    processor = import_module("vllm.v1.engine.output_processor").OutputProcessor
    original = processor._update_stats_from_finished
    counters = {f.name: Counter(PREFIX + f.name, f"Snowball {f.name}") for f in fields(Usage)}

    @wraps(original)
    def observe(self, req_state, finish_reason, iteration_stats):
        result = original(self, req_state, finish_reason, iteration_stats)
        # The detokenizer retains special IDs, even when removed from the text.
        # A cancelled request can bypass this callback. Check the native delta.
        if iteration_stats is not None and req_state.detokenizer is not None:
            counts = count_output(req_state.detokenizer.output_token_ids, str(finish_reason))
            for name, value in asdict(counts).items():
                counters[name].inc(value)
        return result

    processor._update_stats_from_finished = observe


def snapshot(body: bytes) -> dict[str, int]:
    """Sum all engines' counters in one Prometheus response."""
    if body.startswith(b"\x1f\x8b"):
        body = gzip.decompress(body)
    names = {PREFIX + f.name + "_total": f.name for f in fields(Usage)}
    names[NATIVE] = "native"
    lines = [line for line in body.decode().splitlines() if line.startswith((PREFIX, NATIVE))]
    totals: dict[str, int] = {}
    for family in text_string_to_metric_families("\n".join(lines)):
        for sample in family.samples:
            if key := names.get(sample.name):
                if not sample.value.is_integer() or sample.value < 0:
                    raise ValueError(f"Invalid token counter {key}")
                totals[key] = totals.get(key, 0) + int(sample.value)
    if missing := set(names.values()) - totals.keys():
        raise ValueError(f"Missing counters {sorted(missing)}")
    return totals


class ReleaseMeter:
    """Log aggregate usage at the same boundaries as the evaluation controller."""

    def __init__(self, app: ASGIApp):
        self.app = app
        install_meter()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].rstrip("/") != "/metrics":
            await self.app(scope, receive, send)
            return
        parts = bytearray()

        async def capture(message: Message) -> None:
            await send(message)
            if message["type"] == "http.response.body":
                parts.extend(message.get("body", b""))
                if not message.get("more_body"):
                    try:
                        totals = snapshot(bytes(parts))
                    except (ValueError, gzip.BadGzipFile, EOFError) as exc:
                        logger.warning("Incomplete Snowball metrics scrape (%s)", type(exc).__name__)
                        return
                    logger.info("%s%s", LOG_MARKER, json.dumps(totals, sort_keys=True))

        await self.app(scope, receive, capture)


def window(before: dict[str, int], after: dict[str, int], record: dict[str, Any]) -> Usage:
    """Verify an isolated interval against the native campaign record."""
    native = record["inference_metrics"]["generation_tokens"]
    if native <= 0 or after["native"] - before["native"] != native:
        raise ValueError("Scrapes do not match the campaign record")
    delta = {f.name: after[f.name] - before[f.name] for f in fields(Usage)}
    if min(delta.values()) < 0 or not delta["requests"] or delta["generated"] != native:
        raise ValueError("Incomplete or reset output counters")
    if delta["malformed"] or delta["reasoning"] > native:
        raise ValueError("Ambiguous reasoning boundaries")
    return Usage(**delta)
