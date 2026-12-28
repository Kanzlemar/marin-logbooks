# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the official Taskforge quality report for the registered math slots."""

import argparse
import json
from collections import Counter, defaultdict

from rigging.filesystem.storage_path import StoragePath
from taskforge.cohort_quality import FAMILY_POLICIES, FAMILY_QUALITY, final_quality, source_id, summarize_quality
from taskforge.driver import input_key
from taskforge.model.quality import QualityCheck, QualityStatus
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality import CANONICAL_REPLY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runs", type=StoragePath)
    parser.add_argument("wave")
    args = parser.parse_args()
    report_root = args.runs / "quality" / args.wave
    policies = FAMILY_POLICIES.validate_json((report_root / "seed-manifest.json").read_bytes())
    workpieces = []
    pattern = args.root / "p1/driver-inputs/chat" / f"{args.wave}-*/sample.json"
    for index in sorted(pattern.glob(), key=str):
        for row in json.loads(index.read_text())["sample"]:
            path = args.runs / index.parent.name / str(input_key(row["proposal"])) / "workpiece.json"
            workpieces.append(WORKPIECE.validate_json(path.read_bytes()))
    expected = sum(len(policy.assignments) for policy in policies)
    if len(workpieces) != expected or any(piece.terminal is None for piece in workpieces):
        raise ValueError("The registered math wave is missing terminal workpieces")
    report = summarize_quality(workpieces, policies)
    (report_root / "family-report-indexed.json").write_bytes(FAMILY_QUALITY.dump_json(report, indent=2))
    for family in report:
        findings = [(row.check, row.status, len(row.offending_workpiece_ids)) for row in family.cohort_findings]
        checks = {name: row.counts for name, row in family.checks.items()}
        print("P1_MATH_QUALITY", family.family, family.task_count, checks, findings, family.category_counts, flush=True)
    families = {assignment.input_id: policy.family for policy in policies for assignment in policy.assignments}
    oracles = defaultdict(Counter)
    for piece in workpieces:
        if piece.terminal is not Terminal.ACCEPTED:
            continue
        family = families[source_id(piece)]
        quality = final_quality(piece)
        if quality is None or piece.submission is None:
            oracles[family]["missing_receipt"] += 1
            continue
        ids = {resource.path for resource in piece.submission.task.resources.oracle}
        if CANONICAL_REPLY not in ids:
            oracles[family]["missing_canonical_file"] += 1
        else:
            outcome = next(check for check in quality.checks if check.check is QualityCheck.ORACLE)
            oracles[family][outcome.status] += 1
            oracles[family].update(finding.rule for finding in outcome.findings)
        for probe in quality.replay:
            if probe.status is QualityStatus.FAIL:
                print("P1_MATH_PROBE_FAILURE", family, piece.id, probe.probe, probe.reward, flush=True)
    for family, results in oracles.items():
        print("P1_MATH_CANONICAL_REPLIES", family, dict(results), flush=True)


if __name__ == "__main__":
    main()
