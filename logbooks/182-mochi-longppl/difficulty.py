# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare Qwen and Mochi on aligned tokens stratified solely by short-context loss.

Run with --panel book BOOK.gz QBOOK MBOOK --panel code CODE.gz QCODE MCODE.
Short and full losses are nats per matched token, gain = short minus full.
The primary subset requires both short losses >=2 and a gap <=0.5 nats.
Restricting the starting gap mechanically links the gain and full-loss gaps.
These observational comparisons do not identify a causal effect of training.
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from transformers import PreTrainedTokenizerFast

from experiments.marin_tokenizer import marin_tokenizer

from .forecast import PROJECT_OVERLAP
from .paired import (
    LN2,
    SELECTORS,
    Panel,
    _estimate,
    _identity,
    _metrics,
    aligned_tokens,
    analysis,
    document_weights,
    documents_for_panel,
    overlapping_uid,
    ref,
)
from .weighting import TOKENIZER_REVISION

SHORT_CUTOFF = 2.0
GAP = 0.5
BIN_CUTS = (0.5, 1.0, SHORT_CUTOFF, 4.0)
CONDITIONS = ("4k", "64k")


def strata(recent: np.ndarray) -> dict[str, np.ndarray]:
    """Select strata from [token, selector] suffix losses in nats, independently of full losses."""
    q, m = recent.T
    gap = np.abs(q - m)
    hard = np.minimum(q, m) >= SHORT_CUTOFF
    easy = np.maximum(q, m) < SHORT_CUTOFF
    matched = gap <= GAP
    groups = {
        "aligned": np.ones(len(q), dtype=bool),
        "matched": matched,
        "both_easy": easy,
        "both_hard": hard,
        "matched_easy": easy & matched,
        "matched_hard": hard & matched,
        "tight_hard": hard & (gap <= GAP / 2),
        "loose_hard": hard & (gap <= 2 * GAP),
    }
    a, b = np.searchsorted(BIN_CUTS, recent, side="right").T
    bins = range(len(BIN_CUTS) + 1)
    groups.update({f"q{i}_m{j}": (a == i) & (b == j) for i in bins for j in bins})
    return groups


@dataclass(frozen=True)
class Draws:
    names: tuple[str, ...]
    tokens: np.ndarray
    documents: np.ndarray
    # [draw, stratum, selector, recent/full/full-below-cutoff]
    means: np.ndarray


def bootstrap(source: str, docs: list[np.ndarray]) -> Draws:
    """Pool paired token losses over common within-source resamples of whole documents."""
    names = tuple(strata(docs[0][:, :, 0]))
    pooled = []
    for loss in docs:
        masks = np.stack(list(strata(loss[:, :, 0]).values())).astype(float)
        features = np.concatenate((loss, loss[:, :, 1:] < SHORT_CUTOFF), axis=2)
        pooled.append(np.column_stack((masks.sum(axis=1), masks @ features.reshape(len(loss), 6))))
    totals = np.stack(pooled)
    weights = document_weights(source, len(docs))
    sums = (weights @ totals.reshape(len(docs), -1)).reshape(len(weights), len(names), -1)
    means = ref._ratio(sums[:, :, 1:], sums[:, :, :1]).reshape(len(weights), len(names), 2, 3)
    return Draws(names, sums[0, :, 0], (totals[:, :, 0] > 0).sum(axis=0), means)


def summarize(sources: list[Draws]) -> dict:
    """Sum sample counts and average domain means, requiring support in each domain per draw."""
    means = np.mean([d.means for d in sources], axis=0)
    output = {}
    for i, name in enumerate(sources[0].names):
        q, m = means[:, i, 0], means[:, i, 1]
        item = {
            "tokens": int(sum(d.tokens[i] for d in sources)),
            "documents": int(sum(d.documents[i] for d in sources)),
        }
        for model, row in zip((*SELECTORS, "qwen_minus_mochi"), (q, m, q - m), strict=True):
            item[model] = {**_metrics(row[:, :2]), "full_below_cutoff": _estimate(row[:, 2])}
        output[name] = item
    return output


def load_tokenizers(checkpoint: str, local_qwen: Path | None) -> list:
    """Use the pinned Qwen tokenizer with normalization disabled, as during scoring."""
    repo, _, revision = checkpoint.partition("@")
    if not repo.startswith("Qwen/") or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a pinned Qwen checkpoint")
    qwen = PreTrainedTokenizerFast.from_pretrained(local_qwen or repo, revision=revision, local_files_only=True)
    qwen.backend_tokenizer.normalizer = None
    mochi = PreTrainedTokenizerFast.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION, local_files_only=True)
    return [qwen, mochi]


def compare(panels: list[Panel], conditions: list[str], local_qwen: Path | None, overlap: str | None) -> dict:
    """Verify token-loss panels and run separate short-loss matches for each suffix."""
    if {p.source for p in panels} != {"book", "code"} or len(panels) != 2:
        raise ValueError("Supply exactly one book and one code panel")
    identities = (_identity(panels[0].qwen), _identity(panels[0].mochi))
    if identities[0][0] != "qwen" or identities[1][:2] != ("ctx262k", "d6144"):
        raise ValueError("Expected Qwen and full Mochi scores")
    tokenizers = load_tokenizers(identities[0][2], local_qwen)
    fingerprints = {}
    datasets = {}
    outcomes = {}
    for condition in conditions:
        draws = {}
        clean = None
        for panel in panels:
            paths = [panel.qwen, panel.mochi]
            if tuple(map(_identity, paths)) != identities:
                raise ValueError("Model or attention settings changed across sources")
            fingerprints[panel.source] = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            docs, digest = documents_for_panel(panel, paths, condition, tokenizers)
            datasets[panel.source] = digest
            aligned = {uid: aligned_tokens(*docs[uid])[2] * LN2 for uid in sorted(docs)}
            draws[panel.source] = bootstrap(panel.source, list(aligned.values()))
            if panel.source == "code" and overlap is not None:
                excluded = overlapping_uid(digest, aligned, overlap)
                clean = bootstrap("code", [x for uid, x in aligned.items() if uid != excluded])
        result = {key: summarize([draw]) for key, draw in draws.items()}
        result["equal_domain"] = summarize(list(draws.values()))
        if clean is not None:
            result["exclude_overlap"] = summarize([draws["book"], clean])
        outcomes[condition] = result
    return {
        "models": dict(zip(SELECTORS, identities, strict=True)),
        "tokenizer_sha256": [hashlib.sha256(t.backend_tokenizer.to_str().encode()).hexdigest() for t in tokenizers],
        "score_sha256": fingerprints,
        "datasets": datasets,
        "overlap_digest": overlap,
        "resamples": analysis.RESAMPLES,
        "lower_inclusive_bin_edges_nats": BIN_CUTS,
        "short_cutoff_nats": SHORT_CUTOFF,
        "gap_nats": GAP,
        "outcomes": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", action="append", nargs=4, metavar=("SOURCE", "CORPUS", "QWEN", "MOCHI"), required=True
    )
    parser.add_argument("--condition", action="append", choices=CONDITIONS)
    parser.add_argument("--qwen-tokenizer", type=Path, help="Exact tokenizer directory for the pinned checkpoint")
    parser.add_argument("--audit-overlap", action="store_const", const=PROJECT_OVERLAP)
    args = parser.parse_args()
    panels = [Panel(source, Path(corpus), Path(q), Path(m)) for source, corpus, q, m in args.panel]
    print(
        json.dumps(
            compare(panels, args.condition or list(CONDITIONS), args.qwen_tokenizer, args.audit_overlap), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
