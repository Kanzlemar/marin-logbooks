# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline weighting sweep on the frozen LongPPL recipe comparison."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from transformers import PreTrainedTokenizerFast

from experiments.marin_tokenizer import marin_tokenizer

from .forecast import PROJECT_OVERLAP
from .paired import (
    LN2,
    Panel,
    _estimate,
    _identity,
    aligned_tokens,
    document_weights,
    documents_for_panel,
    overlapping_uid,
    ref,
)
from .recipes import ARMS, DONORS, TARGET, compare, score_file, winners

TOKENIZER_REVISION = import_module("logbooks.169-mochiko-context.corpus").TOKENIZER_REVISION
TEMPERATURES = (0.1, 0.25, 0.5, 1.0, 2.0)
METHODS = ("hard", *(f"T{t:g}" for t in TEMPERATURES), "linear", "confidence", "uniform")
CLIP = 5.0


def token_weights(selectors: np.ndarray) -> np.ndarray:
    """From [token, selector, recent/full] in nats, return [method, token]."""
    local, full = selectors[:, :, 0], selectors[:, :, 1]
    gain = local - full
    x = gain - ref.MIN_GAIN_NATS
    y = ref.MAX_FULL_NATS - full
    hard = ((x > 0) & (y > 0)).any(axis=1)
    soft = [(expit(x / t) * expit(y / t)).max(axis=1) for t in TEMPERATURES]
    clipped = np.clip(gain, 0, CLIP)
    return np.stack([hard, *soft, clipped.max(axis=1), (clipped * np.exp(-full)).max(axis=1), np.ones(len(hard))])


@dataclass(frozen=True)
class PanelStats:
    loss: np.ndarray
    token_concentration: np.ndarray
    document_concentration: np.ndarray
    hard_mass: np.ndarray
    hard_count: int
    tokens: int


def aggregate(source: str, records: list[np.ndarray]) -> PanelStats:
    """Pool weighted losses within a domain and reuse the identical bootstrap for every recipe."""
    weights = [token_weights(x[:, :2]) for x in records]
    mass = np.array([w.sum(axis=1) for w in weights])
    pooled = mass.sum(axis=0)
    if np.any(pooled <= 0):
        raise ValueError("A weighting method has no support")
    sums = np.stack([w @ x[:, 2:, 1] for w, x in zip(weights, records, strict=True)])
    draws = document_weights(source, len(records))
    numerator = (draws @ sums.reshape(len(records), -1)).reshape(len(draws), len(METHODS), -1)
    loss = ref._ratio(numerator, (draws @ mass)[:, :, None])
    token_concentration = sum(np.square(w).sum(axis=1) for w in weights) / pooled**2
    document_concentration = np.square(mass).sum(axis=0) / pooled**2
    hard_mass = sum(w @ w[0] for w in weights) / pooled
    return PanelStats(loss, token_concentration, document_concentration, hard_mass, int(pooled[0]), int(pooled[-1]))


def balanced(panels: list[PanelStats]) -> PanelStats:
    """Normalize weights within domain and give each domain equal total mass."""
    n = len(panels)
    return PanelStats(
        np.mean([d.loss for d in panels], axis=0),
        sum(d.token_concentration for d in panels) / n**2,
        sum(d.document_concentration for d in panels) / n**2,
        np.mean([d.hard_mass for d in panels], axis=0),
        sum(d.hard_count for d in panels),
        sum(d.tokens for d in panels),
    )


def choose(donors: np.ndarray) -> dict:
    """Hold out each smaller width, scoring the chosen recipe on that width's fixed hard target."""
    folds = {}
    for i, name in enumerate(DONORS):
        train = np.delete(donors, i, axis=1).mean(axis=1)
        picks = train.argmin(axis=1)
        held = donors[0, i]
        folds[name] = held[picks] - held.min()
    regret = np.mean(list(folds.values()), axis=0)
    return {
        "choice": METHODS[regret.argmin()],
        "regret": dict(zip(METHODS, regret.tolist(), strict=True)),
        "folds": {name: values.tolist() for name, values in folds.items()},
    }


def correlation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation across arms in each paired draw."""
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    return ref._ratio((xc * yc).sum(axis=-1), np.linalg.norm(xc, axis=-1) * np.linalg.norm(yc, axis=-1))


def report(pred: np.ndarray, actual: np.ndarray, hard: np.ndarray) -> dict:
    """Compare the native weighted outcome and regret on a common target."""
    p, a = pred[:, 1:], actual[:, 1:]
    mae = np.abs(p - a).mean(axis=1)
    zero = np.abs(a).mean(axis=1)
    intervals = [_estimate(delta) for delta in a.T]
    return {
        "actual": dict(zip(ARMS[1:], intervals, strict=True)),
        "mean_ci_width": float(np.mean([e["high"] - e["low"] for e in intervals])),
        "mae": _estimate(mae),
        "zero": _estimate(zero),
        "mae_minus_zero": _estimate(mae - zero),
        "correct_signs": int((p[0] * a[0] > 0).sum()),
        "pearson": _estimate(correlation(p, a)),
        "spearman": _estimate(correlation(rankdata(pred, axis=1), rankdata(actual, axis=1))),
        "best": winners(actual),
        "native": compare(actual, pred),
        "fixed": compare(hard, pred),
    }


def summarize(data: PanelStats) -> dict:
    """Keep donor-only selection separate from verification of the two D2048 save policies."""
    loss = data.loss.reshape(*data.loss.shape[:2], -1, len(ARMS))
    delta = loss - loss[:, :, :, :1]
    donors = delta[:, :, : len(DONORS)]
    pred = donors.mean(axis=2)
    output = {"tokens": data.tokens, "hard_tokens": data.hard_count, "selection": choose(donors[0]), "methods": {}}
    for i, name in enumerate(METHODS):
        row = {
            "token_ess": 1 / data.token_concentration[i],
            "doc_ess": 1 / data.document_concentration[i],
            "hard_mass": data.hard_mass[i],
            "pick": winners(pred[:, i]),
            "forecast": dict(zip(ARMS[1:], pred[0, i, 1:].tolist(), strict=True)),
            "donors": donors[0, i, :, 1:].tolist(),
        }
        for j, policy in enumerate(("raw", "mean"), start=len(DONORS)):
            if j >= delta.shape[2]:
                continue
            checked = report(pred[:, i], delta[:, i, j], delta[:, 0, j])
            effects = np.concatenate([donors[0, i, :, 1:], delta[0, i, j, None, 1:]])
            checked["by_width"] = {
                f"{a}_{b}": float(correlation(effects[u], effects[v]))
                for (u, a), (v, b) in combinations(enumerate((*DONORS, TARGET)), 2)
            }
            row[policy] = checked
        output["methods"][name] = row
    return output


def panel_data(args: argparse.Namespace) -> tuple[dict[str, PanelStats], dict[str, str]]:
    """Build matched panels and fingerprints for one suffix."""
    cohorts = {}
    clean = None
    inputs = {}
    ids = None
    tokenizers = None
    for source, stem, corpus in (("book", "crossbooks", args.books), ("code", "project", args.code)):
        q = args.archive / f"cg169-{stem}262-q35-tok.jsonl"
        m = args.selectors / f"lp182-mochi-1-{source[0]}.jsonl"
        files = [q, m, *(score_file(args.scores, source, size, arm, "raw") for size in DONORS for arm in ARMS)]
        if args.verify:
            files.extend(score_file(args.scores, source, TARGET, arm, kind) for kind in ("raw", "mean") for arm in ARMS)
        current = [_identity(p) for p in files]
        if current[0][:2] != ("qwen", "35B-A3B") or current[1][:2] != ("ctx262k", "d6144"):
            raise ValueError("Expected the two fixed selectors")
        if ids is not None and current != ids:
            raise ValueError("Checkpoints changed across sources")
        ids = current
        if tokenizers is None:
            native = PreTrainedTokenizerFast.from_pretrained(
                marin_tokenizer, revision=TOKENIZER_REVISION, local_files_only=True
            )
            tokenizers = [ref.tokenizer_for(q), native] + [None] * (len(files) - 2)
        inputs.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        docs, digest = documents_for_panel(Panel(source, corpus, q, m), files, args.condition, tokenizers)
        matched = {uid: aligned_tokens(*values)[2] * LN2 for uid, values in docs.items()}
        cohorts[source] = aggregate(source, [matched[k] for k in sorted(matched)])
        if source == "code":
            drop = overlapping_uid(digest, matched, PROJECT_OVERLAP)
            clean = aggregate(source, [matched[k] for k in sorted(matched) if k != drop])
    cohorts["equal_domain"] = balanced([cohorts["book"], cohorts["code"]])
    assert clean is not None
    cohorts["exclude_overlap"] = balanced([cohorts["book"], clean])
    return cohorts, inputs


def simultaneous_bands(effects: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Form approximate joint 95% bands across all contrasts, using paired draws after row zero."""
    se = effects[1:].std(axis=0, ddof=1)
    if np.any(se <= 0):
        raise ValueError("Degenerate bootstrap contrast")
    standardized = (effects[1:] - effects[0]) / se
    maxima = np.abs(standardized).reshape(len(standardized), -1).max(axis=1)
    critical = float(np.quantile(maxima, 0.95))
    return critical, effects[0] - critical * se, effects[0] + critical * se


def joint_check(args: argparse.Namespace) -> dict:
    """Check the single-save family with the same sorted documents and seeded draws for each suffix."""
    conditions = ("4k", "64k")
    effects = []
    for condition in conditions:
        panels, _ = panel_data(argparse.Namespace(**(vars(args) | {"condition": condition, "verify": True})))
        loss = panels["equal_domain"].loss
        target = loss.reshape(*loss.shape[:2], -1, len(ARMS))[:, :, len(DONORS)]
        effects.append(target[:, :, 1:] - target[:, :, :1])
    critical, low, high = simultaneous_bands(np.stack(effects, axis=1))
    return {
        "conditions": conditions,
        "methods": METHODS,
        "alternatives": ARMS[1:],
        "critical": critical,
        "contrasts": low.size,
        "exclude_zero": int(((low > 0) | (high < 0)).sum()),
        "low": low.tolist(),
        "high": high.tolist(),
    }


def run(args: argparse.Namespace) -> dict:
    if args.condition == "joint":
        if not args.verify:
            raise ValueError("Joint check needs --verify")
        return joint_check(args)
    cohorts, inputs = panel_data(args)
    return {"condition": args.condition, "sha256": inputs, "results": {k: summarize(v) for k, v in cohorts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "selectors", "scores", "books", "code"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--condition", choices=("4k", "64k", "joint"), required=True)
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(run(parser.parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
