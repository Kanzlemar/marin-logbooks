# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real MRCR answer perplexity and causal controls on randomized identifier retrieval.

Build with 'build --mrcr ORACLE16.gz --lookup EVAL16.gz --out CONTROL.gz'.
Score all rows and conditions together, then 'analyze --corpus CONTROL.gz REF.jsonl OTHER.jsonl'.
Changes are candidate minus reference on paired examples. Positive swap minus placebo
loss means the original answer becomes less likely when the queried key changes hands.
"""

import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path

import numpy as np

analysis = import_module("logbooks.169-mochiko-context.analysis")
measure = import_module("logbooks.169-mochiko-context.measure")
mrcr = import_module("logbooks.169-mochiko-context.mrcr")
write_panel = import_module("logbooks.169-mochiko-context.long_agents").write_panel
Example = measure.Example

CONDITIONS = {"mrcr": mrcr.CONDITIONS, "lookup": ("4k", "full", "decoy", "swap", "placebo")}
MRCR_SHA256 = "bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682"
LOOKUP_SHA256 = "2ed8f9a04f6a055adeafe586a88df5c48ee513e25a4758282f0424a69138bb7e"
FACT = re.compile(r"Reference ([0-9]{5}) has tracking number ([0-9]{12})\.")


def lookup_controls(ex: Example) -> Example:
    """Add three remote distractors. Leave the suffix, answer position relative to query, and query intact."""
    full, recent = ex.prompts["full"], ex.prompts["4k"]
    matches = list(FACT.finditer(full))
    if len(matches) != 4 or len({m[1] for m in matches}) != 4 or len({m[2] for m in matches}) != 4:
        raise ValueError(f"Expected four unique bindings for {ex.uid}")
    fact = matches[0]
    key, answer = fact.groups()
    if ex.target != " " + answer or not full.endswith(f"Reference {key} has tracking number"):
        raise ValueError(f"Query and answer do not match the remote evidence for {ex.uid}")
    decoy = ex.prompts["decoy"]
    if decoy != full[: fact.start(2)] + str(1099999999999 - int(answer)) + full[fact.end(2) :]:
        raise ValueError(f"Decoy must replace only the remote number for {ex.uid}")
    if not decoy.endswith(recent) or not full.endswith(recent) or full.count(answer) != 1:
        raise ValueError(f"Answer leaks into a control for {ex.uid}")
    rng = random.Random(f"182-distant-{ex.uid}")
    keys = [m[1] for m in matches]
    values = [m[2] for m in matches]
    for _ in range(3):
        while (new_key := str(rng.randrange(10000, 100000))) in keys:
            continue
        while (new_value := str(rng.randrange(10**11, 10**12))) in values:
            continue
        keys.append(new_key)
        values.append(new_value)

    # In the two permutations, every value stays at precisely the same byte offset.
    def prompt(order: tuple[int, ...], value: str) -> str:
        cluster = "\n".join(
            f"Reference {keys[i]} has tracking number {v}." for i, v in zip(order, [*values[-3:], value], strict=True)
        )
        return full[: fact.start()] + cluster + full[fact.end() :]

    original = (4, 5, 6, 0)
    prompts = {
        "4k": recent,
        "full": prompt(original, answer),
        "decoy": prompt(original, decoy[fact.start(2) : fact.end(2)]),
        "swap": prompt((4, 5, 0, 6), answer),
        "placebo": prompt((5, 4, 6, 0), answer),
    }
    return replace(ex, prompts=prompts, needles=len(keys))


def build(oracle: str, lookup: str, out: Path) -> str:
    """Pin both input files, then reproduce all MRCR prompts and expand each random lookup."""
    oracle_digest, tasks = measure.read_examples(oracle, 0, ["mrcr"])
    lookup_digest, bindings = measure.read_examples(lookup, 0, ["lookup"])
    if oracle_digest != MRCR_SHA256 or lookup_digest != LOOKUP_SHA256:
        raise ValueError("Expected the two frozen 16K panels from #169")
    return write_panel(out, [*tasks, *(lookup_controls(ex) for ex in bindings)])


def _report(paths: list[Path], files: list[dict], source: str, rows: list, weights: np.ndarray) -> list[dict]:
    sizes = weights @ np.array([r.n_bytes for r in rows])[:, None]
    bpb = {
        c: (weights @ np.array([[f[source, r.uid, c].bits for f in files] for r in rows])) / sizes
        for c in CONDITIONS[source]
    }
    metrics = {f"{c}_bpb": values for c, values in bpb.items()}
    metrics["gain_bpb"] = bpb["4k"] - bpb["full"]
    if source == "lookup":
        metrics["decoy_minus_full_bpb"] = bpb["decoy"] - bpb["full"]
        metrics["placebo_minus_full_bpb"] = bpb["placebo"] - bpb["full"]
        metrics["swap_minus_placebo_bpb"] = bpb["swap"] - bpb["placebo"]
        for c in CONDITIONS[source]:
            exact = np.array([[f[source, r.uid, c].greedy_exact for f in files] for r in rows])
            metrics[f"{c}_exact"] = (weights @ exact) / len(rows)
    else:
        metrics["remove_minus_full_bpb"] = bpb["remove_needle"] - bpb["full"]
        metrics["query_minus_oracle_bpb"] = bpb["query"] - bpb["oracle"]

    output = []
    base_ratio = None
    for i, path in enumerate(paths):
        levels = {k: asdict(analysis._estimate(v[:, i])) for k, v in metrics.items()}
        delta = {k: asdict(analysis._estimate(v[:, i] - v[:, 0])) for k, v in metrics.items()} if i else {}
        if source == "mrcr":
            summary = mrcr._recovery(path, files[i], [r.uid for r in rows], weights, None)
            levels["ppl"] = {k: asdict(v) for k, v in summary.ppl.items()}
            levels["recovery"] = asdict(summary.recovery) if summary.recovery is not None else None
            if summary.recovery is not None:
                # The ratio cancels token counts inside a model. Its denominator
                # gate uses per-token nats, exactly as in the original MRCR analysis.
                ratio = metrics["remove_minus_full_bpb"][:, i] / metrics["query_minus_oracle_bpb"][:, i]
                if not i:
                    base_ratio = ratio
                elif base_ratio is not None:
                    delta["recovery"] = asdict(analysis._estimate(ratio - base_ratio))
        output.append({"model": path.name, "levels": levels, "minus_first": delta})
    return output


def analyze(corpus: Path, paths: list[Path]) -> dict:
    """Compare models on identical prompts and targets with paired document resampling."""
    files = [analysis.read_scores(path) for path in paths]
    analysis._check_corpus(corpus, files[0], None, None, 0)
    for other in files[1:]:
        analysis._check_match(files[0], other)
    full = [row for key, row in sorted(files[0].items()) if key[2] == "full"]
    if {r.source for r in full} != CONDITIONS.keys() or files[0].keys() != {
        (r.source, r.uid, c) for r in full for c in CONDITIONS[r.source]
    }:
        raise ValueError("Expected all five conditions for every MRCR and lookup example")
    results = {}
    for source in CONDITIONS:
        rows = [r for r in full if r.source == source]
        if source == "mrcr":
            weights = mrcr._draws(rows)
        else:
            n = len(rows)
            rng = np.random.default_rng(182)
            weights = np.ones((mrcr.RESAMPLES + 1, n))
            weights[1:] = rng.multinomial(n, np.full(n, 1 / n), size=mrcr.RESAMPLES)
        results[source] = dict(examples=len(rows), scores=_report(paths, files, source, rows, weights))
    return dict(
        dataset_hash=full[0].dataset_hash,
        files=[dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        resamples=mrcr.RESAMPLES,
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--mrcr", required=True)
    make.add_argument("--lookup", required=True)
    make.add_argument("--out", required=True, type=Path)
    check = commands.add_parser("analyze")
    check.add_argument("--corpus", required=True, type=Path)
    check.add_argument("scores", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print("dataset_hash", build(args.mrcr, args.lookup, args.out))
    else:
        print(json.dumps(analyze(args.corpus, args.scores), allow_nan=False))


if __name__ == "__main__":
    main()
