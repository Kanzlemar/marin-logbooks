# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compute the repair license threshold on the complete authored content."""

import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import conversation_messages

WIDTH = 13
RESTRICTED_CUTOFF = 0.75
TOKEN = re.compile(r"\w+|[^\w\s]")
FIRST_PARTY_LICENSE = "openmdw-1.1"


@dataclass(frozen=True, slots=True)
class RepairOverlap:
    full: float
    prompt: float | None


def ngrams(text: str) -> Iterator[tuple[str, ...]]:
    tokens = TOKEN.findall(unicodedata.normalize("NFKC", text).lower())
    return zip(*(tokens[offset:] for offset in range(WIDTH)), strict=False)


def fraction(original: str, repaired: str) -> float:
    """Measure repeated content as a fraction of all repaired 13-gram occurrences."""
    upstream = set(ngrams(original))
    candidates = list(ngrams(repaired))
    if not candidates:
        raise ValueError("Repaired content has no measurable 13-grams")
    return sum(candidate in upstream for candidate in candidates) / len(candidates)


def prompt(task: TaskSpec) -> str:
    return "\n".join(str(message.get("content", "")) for message in conversation_messages(task.context.events))


def content(task: TaskSpec, repo_paths: frozenset[str]) -> str:
    files = {}
    for group in (task.resources.all, task.resources.worker, task.resources.verifier, task.resources.oracle):
        for file in group:
            if file.path not in repo_paths:
                files[file.path] = resource_bytes(file).decode("utf-8", errors="replace")
    grader = task.grader.model_dump(mode="json", exclude={"placement"})
    return "\n".join((prompt(task), json.dumps(grader, sort_keys=True), *[files[path] for path in sorted(files)]))


def repair_overlap(original: TaskSpec, repaired: TaskSpec, repo_paths: frozenset[str]) -> RepairOverlap:
    """Exclude only repository files identified by recorded upstream provenance."""
    repaired_prompt = prompt(repaired)
    return RepairOverlap(
        full=fraction(content(original, repo_paths), content(repaired, repo_paths)),
        prompt=fraction(prompt(original), repaired_prompt) if next(ngrams(repaired_prompt), None) else None,
    )


def repair_license(upstream: str, restricted: bool, overlap: RepairOverlap) -> str:
    if not restricted:
        return upstream
    if overlap.full >= RESTRICTED_CUTOFF:
        raise ValueError("Restricted repair needs another attempt or must be discarded")
    return FIRST_PARTY_LICENSE
