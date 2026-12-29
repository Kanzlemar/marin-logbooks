# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Phase 1C: Exact gold-grid check for ARC-AGI-2 short (P<=64) and non-runaway medium (65..128) hits.

Downloads the pinned ARC-AGI-2 archive (same commit SHA-256 as experiments/evaluation/benchmarks/arc_agi.py),
joins every Arm D and Arm 0 ARC-AGI-2 short-period and residual-medium hit from phase1b_armD_loop_audit.json
against its exact reference output grid (`test_output`), and checks whether the repeated span appears in
the gold grid (exact compact match, 2x repeat in gold, or digit-row match).
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory

ARC_AGI_2_REVISION = "f3283f727488ad98fe575ea6a5ac981e4a188e49"
ARC_AGI_2_URL = f"https://codeload.github.com/arcprize/ARC-AGI-2/tar.gz/{ARC_AGI_2_REVISION}"
ARC_AGI_2_SHA256 = "179681bc01d55810ee0e90d2717ef04b8d130496541c4853479a8d6fffa4b975"
IN_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1b_armD_loop_audit.json"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1c_gold_grid_check.json"


def _load_arc_gold_by_row() -> dict[int, dict[str, Any]]:
    tmp = Path("/tmp/arc-agi-2.tar.gz")
    if not tmp.exists():
        urllib.request.urlretrieve(ARC_AGI_2_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    assert digest == ARC_AGI_2_SHA256, f"SHA-256 mismatch: {digest}"
    tasks: dict[str, Any] = {}
    with tarfile.open(tmp, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".json"):
                continue
            parts = Path(m.name).parent.parts[1:]
            if parts == ("data", "evaluation"):
                f = tf.extractfile(m)
                assert f is not None
                tasks[Path(m.name).stem] = json.load(f)
    by_row: dict[int, dict[str, Any]] = {}
    idx = 0
    for tid in sorted(tasks):
        t = tasks[tid]
        for test_i, test in enumerate(t["test"]):
            by_row[idx] = {
                "task_id": tid,
                "test_index": test_i,
                "test_input": test["input"],
                "test_output": test["output"],
                "train_outputs": [p["output"] for p in t["train"]],
            }
            idx += 1
    return by_row


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _digits(s: str) -> str:
    return "".join(re.findall(r"\d+", s))


def _check_against_gold(unit: str, gold_grid: list[list[int]], input_grid: list[list[int]]) -> dict[str, Any]:
    gold_json = _compact(json.dumps(gold_grid))
    in_json = _compact(json.dumps(input_grid))
    gold_digits = _digits(gold_json)
    in_digits = _digits(in_json)
    # Also check row-level repetition in gold grid
    gold_rows_str = [_compact(json.dumps(r)) for r in gold_grid]
    max_consec_same_gold_row = 1
    cur = 1
    for i in range(1, len(gold_rows_str)):
        if gold_rows_str[i] == gold_rows_str[i - 1]:
            cur += 1
            max_consec_same_gold_row = max(max_consec_same_gold_row, cur)
        else:
            cur = 1
    # Longest constant-cell run within any gold row
    max_cell_run = 0
    for row in gold_grid:
        c = 1
        for j in range(1, len(row)):
            if row[j] == row[j - 1]:
                c += 1
                max_cell_run = max(max_cell_run, c)
            else:
                c = 1

    u_c = _compact(unit)
    u_d = _digits(unit)
    # Check 1x, 2x, 3x of repeated unit in gold_json or gold_digits
    in_gold_1x = bool(len(u_c) >= 2 and u_c in gold_json)
    in_gold_2x = bool(len(u_c) >= 2 and (u_c * 2) in gold_json)
    in_gold_3x = bool(len(u_c) >= 2 and (u_c * 3) in gold_json)
    in_gold_d2 = bool(len(u_d) >= 2 and (u_d * 2) in gold_digits)
    in_gold_d3 = bool(len(u_d) >= 2 and (u_d * 3) in gold_digits)
    in_input_2x = bool(len(u_c) >= 2 and (u_c * 2) in in_json)
    in_input_d2 = bool(len(u_d) >= 2 and (u_d * 2) in in_digits)
    return {
        "gold_shape": [len(gold_grid), len(gold_grid[0]) if gold_grid else 0],
        "gold_max_consec_same_row": max_consec_same_gold_row,
        "gold_max_cell_run": max_cell_run,
        "in_gold_1x": in_gold_1x,
        "in_gold_2x": in_gold_2x,
        "in_gold_3x": in_gold_3x,
        "in_gold_digits_2x": in_gold_d2,
        "in_gold_digits_3x": in_gold_d3,
        "in_input_2x": in_input_2x or in_input_d2,
        "appears_in_gold_repeat": in_gold_2x or in_gold_d2,
    }


def _row_num(key: str) -> int:
    # e.g. "arc-agi-2.tar.gz:15::t1"
    m = re.search(r":(\d+)::t", key)
    assert m is not None, f"Cannot parse row index from {key}"
    return int(m.group(1))


def main() -> int:
    gold_by_row = _load_arc_gold_by_row()
    fs, path = fs_factory.url_to_fs(IN_S3)
    with fs.open(path, "rb") as f:
        audit = json.loads(f.read().decode("utf-8"))

    def _eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
        arc_recs = [r for r in records if r["benchmark"] == "arc-agi-2"]
        enriched = []
        n_in_gold_2x = 0
        n_in_gold_3x = 0
        n_in_input_2x = 0
        n_runaway = 0
        n_finished = 0
        n_correct = 0
        n_finished_in_gold = 0
        for r in arc_recs:
            g = gold_by_row[_row_num(r["key"])]
            chk = _check_against_gold(r["unit_preview"], g["test_output"], g["test_input"])
            is_runaway = bool(r["length_stop"] or r["cheap_115"])
            if is_runaway:
                n_runaway += 1
            else:
                n_finished += 1
                if chk["appears_in_gold_repeat"]:
                    n_finished_in_gold += 1
            if r["correct"]:
                n_correct += 1
            if chk["appears_in_gold_repeat"]:
                n_in_gold_2x += 1
            if chk["in_gold_3x"] or chk["in_gold_digits_3x"]:
                n_in_gold_3x += 1
            if chk["in_input_2x"]:
                n_in_input_2x += 1
            enriched.append({**r, "gold_task_id": g["task_id"], "gold_check": chk, "is_runaway": is_runaway})
        return {
            "n_arc": len(arc_recs),
            "n_runaway": n_runaway,
            "n_finished_clean": n_finished,
            "n_correct": n_correct,
            "n_appears_in_gold_2x": n_in_gold_2x,
            "n_appears_in_gold_3x": n_in_gold_3x,
            "n_finished_and_in_gold_2x": n_finished_in_gold,
            "n_appears_in_input_2x": n_in_input_2x,
            "gold_shapes_hist": dict(Counter(f"{e['gold_check']['gold_shape'][0]}x{e['gold_check']['gold_shape'][1]}" for e in enriched).most_common(8)),
            "records": enriched,
        }

    armD_short = _eval_records(audit["short_loop_audit_armD"]["records"])
    arm0_short = _eval_records(audit["short_loop_audit_arm0"]["records"])
    armD_med_nonrun = _eval_records([r for r in audit["residual_medium_armD"]["records"] if not (r["length_stop"] or r["cheap_115"])])
    armD_med_run = _eval_records([r for r in audit["residual_medium_armD"]["records"] if (r["length_stop"] or r["cheap_115"])])

    out = {
        "armD_arc_short_p_le_64": armD_short,
        "arm0_arc_short_p_le_64": arm0_short,
        "armD_arc_medium_nonrunaway": armD_med_nonrun,
        "armD_arc_medium_runaway": armD_med_run,
    }
    ofs, opath = fs_factory.url_to_fs(OUT_S3)
    with ofs.open(opath, "wb") as f:
        f.write(json.dumps(out, indent=2).encode("utf-8"))

    compact = {
        k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in out.items()
    }
    compact["armD_arc_medium_nonrunaway_examples"] = [
        {
            "key": r["key"],
            "period": r["period"],
            "run_len": r["run_len"],
            "resp_len": r["resp_len"],
            "correct": r["correct"],
            "gold_shape": r["gold_check"]["gold_shape"],
            "in_gold_2x": r["gold_check"]["appears_in_gold_repeat"],
            "unit": r["unit_preview"][:100],
        }
        for r in armD_med_nonrun["records"][:10]
    ]
    print("PHASE1C_GOLD_JSON_BEGIN")
    print(json.dumps(compact, indent=2))
    print("PHASE1C_GOLD_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
