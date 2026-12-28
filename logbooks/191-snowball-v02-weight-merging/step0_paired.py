# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired per-item comparison of sealed December-policy records for the Snowball merge plan (Step 0).

Runs in-region. Prints one JSON document between PAIRED-JSON-BEGIN/END markers.
"""

import json
import math
import re
import sys
import traceback
from collections import defaultdict

from evalrecords.records import RunStatus, list_run_dirs, read_record
from evalrecords.rollout_results import benchmark_scores, metric_trial_reduction, summarize_trials, terminal_attempts
from finestore.reader import ReadView

POLICY = "marin-2026-12-10"
ROOTS = ("s3://marin-us-east-02a/marin/evals", "s3://marin-rno2a/marin/evals")
MODELS = {
    "v0.2": ("snowball-arm-a-doom-rlvr-step40", "together-snowball-arm-a-doom-rlvr-step40"),
    "v0.1": ("marin-snowball-67b-a2b-v0.1", "together-marin-snowball-67b-a2b-v0.1"),
    "armA": ("snowball-67b-a2b-packed-longctx-swap-262k", "together-snowball-67b-a2b-packed-longctx-swap-262k"),
    "s1005": ("grug-67b-a2b-datakit-sft-262k-2026-10-05", "together-grug-67b-a2b-datakit-sft-262k-2026-10-05"),
    "s0921": ("sftscale134-base-0921", "together-sftscale134-base-0921"),
}
REFS = json.loads('{"v0.2": {"arc-agi-2": 0.0208, "facts-grounding-v2": 0.2371, "frontierscience-olympiad": 0.36, "frontierscience-research": 0.0167, "genomeqa": 0.2908, "gpqa-diamond": 0.7020000000000001, "ifbench": 0.5233, "imo-answerbench": 0.7888, "imo-proofbench": 0.43450000000000005, "livecodebench": 0.8057, "longbench-v2": 0.4314, "mrcr": 0.2842, "multichallenge": 0.3872, "pdbthink": 0.2697, "physics-verified": 0.5797, "simpleqa-verified": 0.084, "supergpqa-2500": 0.428, "ds-1000": 0.445, "ot-tblite": 0.3055, "swebench-multilingual": 0.33, "swebench-pro-hard": 0.0784, "swebench-science": 0.07629999999999999, "tb2": 0.1434}, "v0.1": {"arc-agi-2": 0.0, "facts-grounding-v2": 0.18109999999999998, "frontierscience-olympiad": 0.36, "frontierscience-research": 0.0167, "genomeqa": 0.3981, "gpqa-diamond": 0.6027, "ifbench": 0.68, "imo-answerbench": 0.5081, "imo-proofbench": 0.11789999999999999, "livecodebench": 0.6834, "longbench-v2": 0.40759999999999996, "mrcr": 0.21350000000000002, "multichallenge": 0.46990000000000004, "pdbthink": 0.2938, "physics-verified": 0.5017, "simpleqa-verified": 0.067, "supergpqa-2500": 0.46880000000000005, "ds-1000": 0.43, "ot-tblite": 0.26780000000000004, "swebench-multilingual": 0.19, "swebench-pro-hard": 0.0392, "swebench-science": 0.0169, "tb2": 0.10859999999999999}, "armA": {"arc-agi-2": 0.0, "facts-grounding-v2": 0.2021, "frontierscience-olympiad": 0.23, "frontierscience-research": 0.0667, "genomeqa": 0.1115, "gpqa-diamond": 0.5875, "ifbench": 0.31329999999999997, "imo-answerbench": 0.43170000000000003, "imo-proofbench": 0.24350000000000002, "livecodebench": 0.5336, "longbench-v2": 0.3618, "mrcr": 0.2758, "multichallenge": 0.2632, "pdbthink": 0.2395, "physics-verified": 0.48009999999999997, "simpleqa-verified": 0.078, "supergpqa-2500": 0.4388, "ds-1000": 0.505, "ot-tblite": 0.3332, "swebench-multilingual": 0.16, "swebench-pro-hard": 0.0784, "swebench-science": 0.0593, "tb2": 0.17980000000000002}, "s1005": {"gpqa-diamond": 0.7525252525252525, "arc-agi-2": 0.013888888888888888, "pdbthink": 0.2543859649122807, "ifbench": 0.3566666666666667, "livecodebench": 0.7990521327014218, "mrcr": 0.18227503021600164, "longbench-v2": 0.36381709741550694, "genomeqa": 0.4285, "supergpqa-2500": 0.3352, "simpleqa-verified": 0.079, "facts-grounding-v2": 0.16004672897196262, "imo-answerbench": 0.6729323308270677, "imo-proofbench": 0.27559523809523806, "physics-verified": 0.5764119601328903, "frontierscience-olympiad": 0.44, "frontierscience-research": 0.0, "multichallenge": 0.22932330827067668, "tb2": 0.10861423220973783, "ds-1000": 0.38, "ot-tblite": 0.24054121693430028, "swebench-multilingual": 0.15, "swebench-pro-hard": 0.0, "swebench-science": 0.0}, "s0921": {"gpqa-diamond": 0.5572390572390572, "arc-agi-2": 0.0027777777777777775, "pdbthink": 0.28362573099415206, "ifbench": 0.5, "livecodebench": 0.7876777251184834, "mrcr": 0.18306071894848622, "longbench-v2": 0.3538767395626243, "genomeqa": 0.42283333333333334, "supergpqa-2500": 0.3464, "simpleqa-verified": 0.068, "facts-grounding-v2": 0.10514018691588785, "imo-answerbench": 0.6359649122807017, "imo-proofbench": 0.20059523809523808, "physics-verified": 0.5033222591362126, "frontierscience-olympiad": 0.39, "frontierscience-research": 0.03333333333333333, "multichallenge": 0.19172932330827067, "tb2": 0.056179775280898875, "ds-1000": 0.24, "ot-tblite": 0.0883729829059829, "swebench-multilingual": 0.03, "swebench-pro-hard": 0.0, "swebench-science": 0.00847457627118644}}')
EVALS = (
    "arc-agi-2 ds-1000 facts-grounding-v2 frontierscience-olympiad frontierscience-research genomeqa gpqa-diamond "
    "ifbench imo-answerbench imo-proofbench livecodebench longbench-v2 mrcr multichallenge ot-tblite pdbthink "
    "physics-verified simpleqa-verified supergpqa-2500 swebench-multilingual swebench-pro-hard swebench-science tb2"
).split()
PAIRS = [("v0.1", "v0.2"), ("s1005", "v0.2"), ("armA", "v0.2"), ("s0921", "v0.2"), ("armA", "s1005"), ("v0.1", "s0921")]
RUN_RE = re.compile(r"^policy-" + re.escape(POLICY) + r"-(?P<rest>.+)-(?P<digest>[0-9a-f]{32})-(?P<commit>[0-9a-f]{12})(?P<dirty>-dirty[0-9a-f]+)?-a(?P<attempt>\d+)$")
Z = 1.959963984540054


def judge_fields(obj, path="", out=None):
    """Collect judge/provider identity strings, skipping anything that looks like a credential."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for key, value in obj.items():
            sub = f"{path}.{key}" if path else key
            low = key.lower()
            if any(bad in low for bad in ("key", "token", "secret", "password", "auth")):
                continue
            if isinstance(value, (str, int, float)) and ("judge" in sub.lower()) and any(
                word in low for word in ("model", "provider", "base_url", "url", "name", "hash", "api")
            ):
                out[sub] = value
            else:
                judge_fields(value, sub, out)
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            judge_fields(value, f"{path}[{index}]", out)
    return out


def find_runs():
    runs = defaultdict(list)
    for root in ROOTS:
        try:
            names = list_run_dirs(root)
        except Exception as exc:
            print(f"list failed {root}: {exc}", file=sys.stderr)
            continue
        print(f"{root}: {len(names)} run dirs", file=sys.stderr)
        for name in names:
            match = RUN_RE.match(name)
            if not match:
                continue
            rest = match["rest"]
            for label, slugs in MODELS.items():
                for slug in slugs:
                    if not rest.startswith(slug + "-"):
                        continue
                    evaluation = rest[len(slug) + 1 :]
                    if evaluation in EVALS:
                        runs[(label, evaluation)].append((root, name, int(match["attempt"]), bool(match["dirty"])))
    return runs


def item_values(scores):
    """Per-item primary value (trial-reduced) and weight, plus the official score recomputed."""
    name, score = max(scores.items(), key=lambda kv: kv[1].coverage.n_scored)
    protocol = score.protocol
    summary, best_of = metric_trial_reduction(protocol, protocol.primary_metric)
    per_item = defaultdict(list)
    for (dataset, source_row, _trial), (value, weight) in score.primary_trials.items():
        per_item[(dataset, source_row)].append((value, weight))
    items = {}
    for key, observations in per_item.items():
        if best_of is not None:
            if len(observations) < best_of:
                continue
            items[key] = (max(v for v, _ in observations), observations[0][1])
        else:
            items[key] = (sum(v for v, _ in observations) / len(observations), observations[0][1])
    official = summarize_trials(
        [(f"{d}:{s}", v, w) for (d, s, _t), (v, w) in score.primary_trials.items()], summary, best_of
    )
    return name, protocol.primary_metric, str(summary), best_of, items, official, score.metrics


def weighted_stats(values):
    """Weighted mean and clustered (per-item) standard error of (value, weight) pairs."""
    total = sum(w for _, w in values)
    mean = sum(v * w for v, w in values) / total
    n = len(values)
    se = math.sqrt(n / (n - 1) * sum((w * (v - mean)) ** 2 for v, w in values)) / total if n > 1 else float("nan")
    return mean, se


def judge_settings(record):
    payload = json.loads(record.model_dump_json())
    settings = (((payload.get("evaluation") or {}).get("curated") or {}).get("settings") or {}).get("judge")
    clean = {}
    for key, value in (settings or {}).items():
        if any(bad in key.lower() for bad in ("key", "token", "secret", "password", "auth")):
            continue
        clean[key] = value
    return clean


def score_run(root, name, record):
    reader = ReadView(record.results_path)
    scores = benchmark_scores(reader, include_trials=True)
    bench, metric, summary, best_of, items, official, metrics = item_values(scores)
    stops = defaultdict(int)
    for row in terminal_attempts(reader).values():
        stops[str(row.get("stop_reason"))] += 1
    stored = None
    for task_metrics in (record.metrics or {}).values():
        if isinstance(task_metrics, dict) and metric in task_metrics:
            stored = task_metrics[metric]
    info = {
        "run": name,
        "results": record.results_path,
        "benchmark": bench,
        "metric": metric,
        "summary": summary,
        "best_of": best_of,
        "n_items": len(items),
        "official": official,
        "stored": stored,
        "length_stop_fraction": metrics.get("length_stop_fraction"),
        "stop_reasons": dict(stops),
        "judge": judge_settings(record),
        "created": str(getattr(record, "created_at", "")),
    }
    return items, info


def main():
    runs = find_runs()
    data, out = {}, {"runs": {}, "models": {}, "pairs": [], "repeat": [], "errors": []}
    for (label, evaluation), candidates in sorted(runs.items()):
        scored = []
        for root, name, attempt, dirty in candidates:
            try:
                record = read_record(f"{root}/{name}/record.json")
            except Exception as exc:
                out["errors"].append(f"read {name}: {type(exc).__name__}: {exc}")
                continue
            entry = {"name": name, "status": str(record.status), "attempt": attempt}
            if record.status == RunStatus.SUCCEEDED:
                try:
                    items, info = score_run(root, name, record)
                    entry.update({k: info[k] for k in ("official", "stored", "n_items", "judge")})
                    scored.append((items, info))
                except Exception as exc:
                    out["errors"].append(f"score {label}|{evaluation} {name}: {type(exc).__name__}: {exc}")
                    traceback.print_exc()
            out["runs"][f"{label}|{evaluation}"] = out["runs"].get(f"{label}|{evaluation}", []) + [entry]
        if not scored:
            continue
        reference = REFS.get(label, {}).get(evaluation)

        def distance(pair):
            info = pair[1]
            values = [v for v in (info["official"][0] if info["official"] else None, info["stored"]) if v is not None]
            if reference is None or not values:
                return 1.0
            return min(abs(v - reference) for v in values)

        items, info = min(scored, key=distance)
        info["reference"] = reference
        info["ref_distance"] = distance((items, info))
        info["n_candidates"] = len(scored)
        data[(label, evaluation)] = items
        out["models"][f"{label}|{evaluation}"] = info
        for i in range(len(scored)):
            for j in range(i + 1, len(scored)):
                left, right = scored[i][0], scored[j][0]
                common = sorted(set(left) & set(right))
                if len(common) < 2:
                    continue
                mean, se = weighted_stats([(left[k][0] - right[k][0], left[k][1]) for k in common])
                out["repeat"].append(
                    {"label": label, "eval": evaluation, "a": scored[i][1]["run"][-45:], "b": scored[j][1]["run"][-45:],
                     "n_common": len(common), "diff": mean, "se_paired": se}
                )
    for evaluation in EVALS:
        for a, b in PAIRS:
            if (a, evaluation) not in data or (b, evaluation) not in data:
                continue
            left, right = data[(a, evaluation)], data[(b, evaluation)]
            common = sorted(set(left) & set(right))
            key_mode = "dataset+row"
            if len(common) < 0.5 * min(len(left), len(right)):
                left = {row: v for (_d, row), v in left.items()}
                right = {row: v for (_d, row), v in right.items()}
                common = sorted(set(left) & set(right))
                key_mode = "row"
            if len(common) < 2:
                out["errors"].append(f"pair {a}-{b} {evaluation}: overlap {len(common)}")
                continue
            diffs = [(left[k][0] - right[k][0], left[k][1]) for k in common]
            mean, se = weighted_stats(diffs)
            ma, sa = weighted_stats([(left[k][0], left[k][1]) for k in common])
            mb, sb = weighted_stats([(right[k][0], right[k][1]) for k in common])
            unpaired = math.hypot(sa, sb)
            win = sum(1 for d, _ in diffs if d > 0)
            loss = sum(1 for d, _ in diffs if d < 0)
            out["pairs"].append(
                {
                    "eval": evaluation,
                    "a": a,
                    "b": b,
                    "n_common": len(common),
                    "n_a": len(data[(a, evaluation)]),
                    "n_b": len(data[(b, evaluation)]),
                    "key": key_mode,
                    "score_a": ma,
                    "score_b": mb,
                    "diff": mean,
                    "se_paired": se,
                    "ci95": [mean - Z * se, mean + Z * se],
                    "z_paired": mean / se if se > 0 else None,
                    "se_unpaired": unpaired,
                    "z_unpaired": mean / unpaired if unpaired > 0 else None,
                    "items_a_better": win,
                    "items_b_better": loss,
                }
            )
    print("PAIRED-JSON-BEGIN")
    print(json.dumps(out, default=str))
    print("PAIRED-JSON-END")


if __name__ == "__main__":
    main()
