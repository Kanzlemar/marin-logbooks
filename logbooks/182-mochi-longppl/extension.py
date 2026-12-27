# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired 65K to 262K extension effects, in bits per byte over complete continuations.

Mochiko uses temporal means of four checkpoints after update zero. Optional
Mochi compares the merged 65K parent against the single 262K endpoint. Each
pair uses the same attention policy for both checkpoints, including the parent.
Effects are later minus parent. Gain is suffix loss minus full loss.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .forecast import DONORS, PILOT, PROJECT_OVERLAP, TARGET
from .paired import _estimate, _identity, analysis, overlapping_uid

SUFFIXES = ("4k", "64k")
LADDER = {**DONORS, 2048: (*PILOT, TARGET)}
HERO_PARENT = 390251
HERO_END = 393491


@dataclass(frozen=True)
class Save:
    size: str
    update: int
    book: Path
    code: Path


def saves(archive: Path, scores: Path, parent_attempt: int | None) -> list[Save]:
    """Resolve the same natural-panel checkpoints as the original width forecast."""
    files = []
    for width, steps in LADDER.items():
        for step in steps:
            if width == 2048:
                suffix = f"262x16dirmean-u{step}" if step else "65dir"
                paths = [archive / f"cg169-{stem}262-d2048-{suffix}-a.jsonl" for stem in ("crossbooks", "project")]
            else:
                paths = [scores / f"lp182-d{width}-u{step}-{letter}.jsonl" for letter in ("b", "c")]
            files.append(Save(f"d{width}", step, *paths))
    if parent_attempt is not None:
        for step, suffix in [(0, f"parent-{parent_attempt}"), (HERO_END - HERO_PARENT, "1")]:
            files.append(
                Save("d6144", step, scores / f"lp182-mochi-{suffix}-b.jsonl", scores / f"lp182-mochi-{suffix}-c.jsonl")
            )
    return files


def verify(files: list[Save]) -> list[dict]:
    """Check paired checkpoint identities, attention policy, and actual training offsets."""
    records = []
    parents = {}
    for save in files:
        identity = _identity(save.book)
        if identity != _identity(save.code) or identity[:2] != ("ctx262k", save.size):
            raise ValueError(f"Unexpected checkpoint at {save}")
        _, _, checkpoint, attention = identity
        with save.book.open() as stream:
            row = json.loads(next(stream))
        if save.size == "d6144":
            step = int(checkpoint.rsplit("/step-", 1)[1])
            if step != HERO_PARENT + save.update:
                raise ValueError(f"Unexpected Mochi save at {save}")
        elif save.update:
            step = row["temporal_steps"][-1]
            if row["temporal_weights"] != [0.25] * 4 or len(row["temporal_steps"]) != 4:
                raise ValueError(f"Expected a four-save mean at {save}")
        else:
            step = int(checkpoint.rsplit("/step-", 1)[1])
        if not save.update:
            parents[save.size] = step, attention
        if parents[save.size] != (step - save.update, attention):
            raise ValueError(f"Unexpected step or changed attention policy at {save}")
        records.append(
            {
                "size": save.size,
                "update": save.update,
                "identity": identity,
                "sha256": {
                    k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("book", save.book), ("code", save.code))
                },
            }
        )
    return records


def panel(source: str, corpus: Path, paths: list[Path]) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Resample each source in sorted document order, pooling bits and bytes before division."""
    files = [analysis._select(path, SUFFIXES, [source]) for path in paths]
    analysis._check_corpus(corpus, files[0], SUFFIXES, [source], 0)
    for other in files[1:]:
        analysis._check_match(files[0], other)
    digest = next(iter(files[0].values())).dataset_hash
    info = {"dataset_hash": digest}
    outcomes = {}
    for suffix in SUFFIXES:
        rows = [score for key, score in sorted(files[0].items()) if key[2] == suffix]
        if source == "code":
            excluded = overlapping_uid(digest, [s.uid for s in rows], PROJECT_OVERLAP)
            groups = {source: rows, "clean_code": [s for s in rows if s.uid != excluded]}
        else:
            groups = {source: rows}
        for name, selected in groups.items():
            raw = analysis._draws(selected, files, analysis.RESAMPLES, analysis.SEED)["micro"]
            outcomes.setdefault(name, {})[suffix] = raw.reshape(len(raw), len(files), 2)
            info[name] = {"documents": len(selected), "target_bytes": sum(s.n_bytes for s in selected)}
    return info, outcomes


def metrics(values: np.ndarray) -> dict:
    recent, full = values.T
    return {"short_bpb": _estimate(recent), "full_bpb": _estimate(full), "gain_bpb": _estimate(recent - full)}


def trajectories(files: list[Save], draws: np.ndarray) -> dict:
    """Compute each paired difference before taking bootstrap quantiles."""
    out = {}
    parents = {}
    for save, row in zip(files, draws.swapaxes(0, 1), strict=True):
        if save.update == 0:
            out[save.size] = {"parent": metrics(row), "updates": {}}
            parents[save.size] = row
            continue
        out[save.size]["updates"][save.update] = {"level": metrics(row), "change": metrics(row - parents[save.size])}
    return out


def compare(files: list[Save], books: Path, code: Path) -> dict:
    """Report paired changes in each source, equally weighted, and omitting the audited overlap."""
    records = verify(files)
    book_meta, book_draws = panel("book", books, [s.book for s in files])
    code_meta, code_draws = panel("code", code, [s.code for s in files])
    outcomes = {}
    for suffix in SUFFIXES:
        b, c, clean = book_draws["book"][suffix], code_draws["code"][suffix], code_draws["clean_code"][suffix]
        outcomes[suffix] = {
            "book": trajectories(files, b),
            "code": trajectories(files, c),
            "equal_domain": trajectories(files, (b + c) / 2),
            "exclude_overlap": trajectories(files, (b + clean) / 2),
        }
    return {
        "resamples": analysis.RESAMPLES,
        "models": records,
        "book": book_meta,
        "code": code_meta,
        "outcomes": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "scores", "books", "code"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--parent-attempt", type=int, help="Include Mochi with this parent evaluation attempt number")
    args = parser.parse_args()
    files = saves(args.archive, args.scores, args.parent_attempt)
    print(json.dumps(compare(files, args.books, args.code), allow_nan=False))


if __name__ == "__main__":
    main()
