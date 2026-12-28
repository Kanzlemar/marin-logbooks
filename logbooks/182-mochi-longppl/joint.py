# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Retrospective width transfer and equivalent-token checks for the 262K study."""

import argparse
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

from .paired import _identity
from .recipes import ARMS, DONORS, TARGET, progress, score_file

horizon = import_module("logbooks.169-mochiko-context.horizon_262")
analysis = import_module("logbooks.169-mochiko-context.analysis")
BUDGET = horizon.BUDGETS
PIVOT = 0.07
POWERS = (0.0, 0.05, 0.125, 0.25, 0.5, 1.0)
METRICS = ("short4", "gain4", "gain64", "full", "short64")
type Series = dict[int, np.ndarray]


def metrics(short: np.ndarray, far: np.ndarray, full: np.ndarray) -> np.ndarray:
    return np.stack((short, short - full, far - full, full, far), axis=-1)


def ordinary(scores: Path, corpus: Path, group: str, grid: dict[str, tuple[int, ...]]) -> dict[str, Series]:
    """Validate checkpoints and pool bytes by source with #169 paired draws."""
    pairs = [(size, t) for size, steps in grid.items() for t in steps]
    panels = horizon.panel_paths(corpus, group)
    raw = np.mean([horizon._read(scores, tag, panel, pairs, []) for tag, panel in panels.items()], axis=0)
    data = metrics(raw[..., 0], raw[..., 2], raw[..., 3])
    return {d: {t: data[i] for i, (size, t) in enumerate(pairs) if d == size} for d in grid}


def pilots(scores: Path, recipes: Path, size: str) -> np.ndarray:
    """Use paired raw checkpoints at the five registered recipe budgets."""
    samples = []
    caps = ["4k", "64k"]
    for tag in horizon.GROUPS["cross"]:
        source = horizon.PANELS[tag][0]
        base = analysis._select(scores / f"cg169-{tag}-{size}-65dir-a.jsonl", caps, [source])
        files = []
        for arm in ARMS:
            path = score_file(recipes, source, size, arm, "raw")
            rows = analysis._select(path, caps, [source])
            analysis._check_match(base, rows)
            if size == TARGET and arm == "ordinary":
                archive = scores / f"cg169-{tag}-{size}-262x16dir-u128-a.jsonl"
                original = analysis._select(archive, caps, [source])
                analysis._check_match(original, rows)
                if _identity(path) != _identity(archive) or any(
                    r.n_tokens != original[k].n_tokens for k, r in rows.items()
                ):
                    raise ValueError("Reevaluation changed the ordinary checkpoint or target lengths")
            files.append(rows)
        views = horizon._samples(base, [source], caps, files)[source]
        samples.append(metrics(views["4k"], views["64k"], views["full"]))
    return np.mean(samples, axis=0)


def clock(x: np.ndarray, beta: float) -> np.ndarray:
    """Log progress at zero power, otherwise a power law with a finite plateau."""
    z = np.log(x / PIVOT)
    return z if beta == 0 else -np.expm1(-beta * z) / beta


def width(size: str) -> float:
    return np.log2(int(size[1:]) / 1024)


@dataclass(frozen=True)
class Fit:
    power: float
    slopes: np.ndarray
    residual: float

    def slope(self, size: str) -> np.ndarray:
        return self.slopes[0] + width(size) * self.slopes[1]


def fit(donors: dict[str, Series], power: float) -> Fit:
    """Eliminate separate width intercepts by centering positive checkpoints."""
    xs, ys = [], []
    for size, rows in donors.items():
        steps = sorted(set(rows) - {0})
        f = clock(np.array(steps) / BUDGET[size], power)
        y = np.stack([rows[t][:, :3] for t in steps])
        xs.append((f - f.mean())[:, None] * np.array([1, width(size)]))
        ys.append(y - y.mean(axis=0))
    design = np.concatenate(xs)
    values = np.concatenate(ys)
    coeff = np.einsum("ak,kij->aij", np.linalg.pinv(design), values)
    error = values[:, 0] - design @ coeff[:, 0]
    return Fit(power, coeff, float(np.sqrt(np.mean(error**2))))


def at_fraction(size: str, rows: Series, fraction: float) -> np.ndarray:
    steps = np.array(sorted(set(rows) - {0}))
    step = np.clip(fraction * BUDGET[size], steps[0], steps[-1])
    i = np.clip(np.searchsorted(steps, step), 1, len(steps) - 1)
    lo, hi = steps[i - 1 : i + 1]
    return rows[lo] + (rows[hi] - rows[lo]) * np.log(step / lo) / np.log(hi / lo)


def estimate(x: np.ndarray) -> list:
    return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]


def forecast(
    donors: dict[str, Series], size: str, prefix: Series, targets: list[int], model: Fit
) -> dict[str, np.ndarray]:
    """Predict without access to later target-width saves. Axes are step, draw, metric."""
    fraction = np.array(targets) / BUDGET[size]
    anchor_steps = sorted(set(prefix) - {0})
    if anchor_steps:
        origins = np.array(anchor_steps) / BUDGET[size]
        anchor = np.mean([prefix[t] for t in anchor_steps], axis=0)
    else:
        origins = np.array([PIVOT])
        anchor = prefix[0] + np.mean([at_fraction(d, r, PIVOT) - r[0] for d, r in donors.items()], axis=0)

    delta = clock(fraction, model.power) - clock(origins, model.power).mean()
    short, g4, g64 = (anchor[:, :3] + delta[:, None, None] * model.slope(size)).transpose(2, 0, 1)
    full = short - g4
    out = {"joint": metrics(short, full + g64, full), "hold": np.stack([prefix[max(prefix)]] * len(targets))}
    changes = []
    for d, rows in donors.items():
        start = np.mean([at_fraction(d, rows, x) for x in origins], axis=0) if anchor_steps else rows[0]
        changes.append(np.stack([at_fraction(d, rows, x) - start for x in fraction]))
    base = anchor if anchor_steps else prefix[0]
    out["fraction"] = base + np.mean(changes, axis=0)
    if len(anchor_steps) >= 2:
        slope = (prefix[anchor_steps[-1]] - prefix[anchor_steps[0]]) / np.log(origins[-1] / origins[0])
        out["local_log"] = anchor + (np.log(fraction) - np.log(origins).mean())[:, None, None] * slope
    return out


def backtest(donors: dict[str, Series], size: str, series: Series, anchors: list[int]) -> dict:
    """Score component and full BPB forecasts jointly across future horizons."""
    fits = [fit(donors, p) for p in POWERS]
    best = min(fits, key=lambda f: f.residual)
    targets = sorted(t for t in series if t > max(anchors))
    observed = np.stack([series[t] for t in targets])
    prefix = {t: series[t] for t in anchors}
    predictions = forecast(donors, size, prefix, targets, best)
    for model in fits:
        predictions[f"power_{model.power}"] = forecast(donors, size, prefix, targets, model)["joint"]
    errors = {k: np.abs(v - observed).mean(axis=0) for k, v in predictions.items()}
    return {
        "power": best.power,
        "fit_rmse": {m.power: m.residual for m in fits},
        "targets": targets,
        "actual": observed[:, 0].tolist(),
        "predicted": {k: v[:, 0].tolist() for k, v in predictions.items()},
        "mae": {k: x[0].tolist() for k, x in errors.items()},
        "vs_hold": [estimate(x) for x in (errors["joint"] - errors["hold"]).T],
        "endpoint_error": [estimate(x) for x in (predictions["joint"][-1] - observed[-1]).T],
    }


def equivalent_speed(levels: np.ndarray, effect: np.ndarray) -> dict:
    """Invert only a rising ordinary 64/128/256 segment, in log update time."""
    prev, mid, after = levels
    down, up = mid - prev, after - mid
    ok = (down > 0) & (up > 0) & (effect >= -down) & (effect <= up)
    logs = np.divide(effect, np.where(effect < 0, down, up), out=np.zeros_like(effect, dtype=float), where=ok)
    valid = np.exp2(logs[1:][ok[1:]])
    return {
        "point": float(2 ** logs[0]) if ok[0] else None,
        "supported_fraction": float(ok[1:].mean()),
        "conditional_interval": np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else None,
    }


def transfer(model: Fit, small: dict[str, np.ndarray]) -> np.ndarray:
    """Fit a donor log-token shift for each arm using local tangents."""
    slopes = []
    for d in small:
        x = progress.WINDOWS[d][-1] / BUDGET[d]
        slopes.append(model.slope(d) * (x / PIVOT) ** -model.power)
    slopes = np.stack(slopes)
    effects = np.stack([v[:, 1:, :3] - v[:, :1, :3] for v in small.values()])
    return (effects * slopes[:, :, None]).sum(axis=0) / (slopes**2).sum(axis=0)[:, None]


def check_recipes(model: Fit, small: dict[str, np.ndarray], large: np.ndarray, series: Series) -> dict:
    shift = transfer(model, small)
    predicted = shift * model.slope(TARGET)[:, None] * ((128 / BUDGET[TARGET]) / PIVOT) ** -model.power
    actual = large[:, 1:] - large[:, :1]
    out = {"repeat_difference": (large[0, 0] - series[128][0]).tolist()}
    for i, label in ((1, "gain4"), (2, "gain64")):
        levels = np.stack([series[t][:, i] for t in (64, 128, 256)])
        repeat = np.stack([series[64][:, i], large[:, 0, i], series[256][:, i]])
        gap = actual[..., i]
        scores = {
            "joint": predicted[..., i],
            "zero": np.zeros_like(gap),
            "mean": np.mean([v[:, 1:, i] - v[:, :1, i] for v in small.values()], axis=0),
        }
        out[label] = {
            "mae": {k: float(np.abs(v[0] - gap[0]).mean()) for k, v in scores.items()},
            "arms": {
                arm: {
                    "predicted": float(scores["joint"][0, j]),
                    "observed": estimate(gap[:, j]),
                    "predicted_speed": float(np.exp(shift[0, j, i])),
                    "observed_speed": equivalent_speed(levels, gap[:, j]),
                    "repeat_speed": equivalent_speed(repeat, gap[:, j]),
                    "full_delta": estimate(actual[:, j, 3]),
                    "short_delta": estimate(actual[:, j, 0 if i == 1 else 4]),
                }
                for j, arm in enumerate(ARMS[1:])
            },
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--recipes", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    curves = ordinary(args.scores, args.corpus, "cross", {d: (0, *steps) for d, steps in horizon.GRID.items()})
    result = {"metrics": METRICS, "curves": {d: {t: v[0].tolist() for t, v in r.items()} for d, r in curves.items()}}
    for d in ("d1536", TARGET):
        donors = {k: curves[k] for k in DONORS if width(k) < width(d)}
        anchor = 64 if d == "d1536" else 128
        result[d] = {
            name: backtest(donors, d, curves[d], anchors)
            for name, anchors in (("cold", [0]), ("warm", [anchor // 4, anchor // 2, anchor]))
        }
    donors = {k: curves[k] for k in DONORS}
    fresh = ordinary(args.scores, args.corpus, "fresh", {TARGET: (0, 64, 512, 1833)})
    result["fresh"] = {
        name: backtest(donors, TARGET, fresh[TARGET], anchors) for name, anchors in (("cold", [0]), ("warm", [64]))
    }
    best = min((fit(donors, p) for p in POWERS), key=lambda m: m.residual)
    small = {d: pilots(args.scores, args.recipes, d) for d in DONORS}
    large = pilots(args.scores, args.recipes, TARGET)
    result["recipe"] = check_recipes(best, small, large, curves[TARGET])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
