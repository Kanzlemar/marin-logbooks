# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare both Qwen sizes to the same Mochi endpoint on a shared short-loss stratum."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .difficulty import CONDITIONS, GAP, SHORT_CUTOFF, load_tokenizers
from .extension import metrics, panel
from .paired import LN2, Panel, _identity, _metrics, aligned_tokens, document_weights, documents_for_panel, ref

MODELS = ("q397", "mochi", "q35")


def common_draws(source: str, docs: list[np.ndarray], gap: float) -> tuple[int, int, np.ndarray]:
    """Select by initial loss alone and keep document draws common to the three models."""
    totals = []
    for values in docs:
        recent = values[:, :, 0]
        keep = (recent.min(axis=1) >= SHORT_CUTOFF) & (np.ptp(recent, axis=1) <= gap)
        totals.append(np.r_[keep.sum(), values[keep].sum(axis=0).ravel()])
    counts = np.stack(totals)
    sums = document_weights(source, len(docs)) @ counts
    return int(sums[0, 0]), int(np.count_nonzero(counts[:, 0])), ref._ratio(sums[:, 1:], sums[:, :1]).reshape(-1, 3, 2)


def contrasts(x: np.ndarray) -> dict[str, np.ndarray]:
    return {
        **dict(zip(MODELS, x.swapaxes(0, 1), strict=True)),
        "q397_minus_mochi": x[:, 0] - x[:, 1],
        "q35_minus_mochi": x[:, 2] - x[:, 1],
        "q397_minus_q35": x[:, 0] - x[:, 2],
    }


def compare(panels: list[tuple[str, Path, list[Path]]]) -> dict:
    """Report full text and three-way hard token comparisons, each balanced by domain."""
    if [s for s, _, _ in panels] != ["book", "code"]:
        raise ValueError("Expected book, then code")
    identities = [_identity(p) for p in panels[0][2]]
    if [m[1] for m in identities] != ["397B-A17B-FP8", "d6144", "35B-A3B"]:
        raise ValueError("Unexpected model order")
    q, m = load_tokenizers(identities[0][2], None)
    small, _ = load_tokenizers(identities[2][2], None)
    if q.backend_tokenizer.to_str() != small.backend_tokenizer.to_str():
        raise ValueError("Qwen tokenizers differ")
    results = {c: {} for c in CONDITIONS}
    byte_panels = {}
    token_panels = {}
    fingerprints = {}
    for source, corpus, paths in panels:
        if [_identity(p) for p in paths] != identities:
            raise ValueError("Model changed between sources")
        fingerprints[source] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        _, byte_panels[source] = panel(source, corpus, paths)
        for c in CONDITIONS:
            docs, _ = documents_for_panel(Panel(source, corpus, *paths[:2]), paths, c, [q, m, small])
            arrays = [aligned_tokens(*docs[k])[2] * LN2 for k in sorted(docs)]
            for gap in (GAP, 2 * GAP):
                token_panels[source, c, gap] = common_draws(source, arrays, gap)
    for c, result in results.items():
        raw = np.mean([byte_panels[s][s][c] for s in byte_panels], axis=0)
        result["all_bytes"] = {k: metrics(v) for k, v in contrasts(raw).items()}
        for gap in (GAP, 2 * GAP):
            pooled = [token_panels[s, c, gap] for s in byte_panels]
            balanced = np.mean([v[2] for v in pooled], axis=0)
            result[f"gap_{gap:g}"] = {
                "support": {s: {"tokens": n, "documents": d} for s, (n, d, _) in zip(byte_panels, pooled, strict=True)},
                "nats": {k: _metrics(v) for k, v in contrasts(balanced).items()},
            }
    return {"models": identities, "score_sha256": fingerprints, "outcomes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", nargs=5, action="append", required=True, metavar=("SOURCE", "CORPUS", "BIG", "MOCHI", "SMALL")
    )
    panels = [(s, Path(c), [Path(p) for p in paths]) for s, c, *paths in parser.parse_args().panel]
    print(json.dumps(compare(panels), allow_nan=False))


if __name__ == "__main__":
    main()
