# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the replayed verifier scores to the pinned MRCR procedural reference."""

import argparse
import json
from difflib import SequenceMatcher
from math import isclose

from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key

REWARD_ROUNDING_TOLERANCE = 5e-7


def read(path):
    return json.loads(path.read_text())


def reference_score(response, reference):
    nonce = reference["nonce"]
    if not response.startswith(nonce):
        return 0.0
    return SequenceMatcher(None, response.removeprefix(nonce), reference["answer"].removeprefix(nonce)).ratio()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--replay", required=True)
    args = parser.parse_args()
    root, replay = StoragePath(args.root), StoragePath(args.replay)
    findings = []
    for report in read(replay / "receipt.json"):
        author = report["author"]
        result = WORKPIECE.validate_json(StoragePath(report["workpiece"]).read_bytes())
        (index,) = (root / f"p1/driver-inputs/chat/mrcr-chat-{author}-*/sample.json").glob()
        for row in read(index)["sample"]:
            proposal = row["proposal"]
            folder = root / "p1/chat-v1" / index.parent.name / str(input_key(proposal))
            original = WORKPIECE.validate_json((folder / "workpiece.json").read_bytes())
            if original.submission is not None and original.submission.digest == report["input_digest"]:
                reference = read(StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json"))
                break
        else:
            raise ValueError(f"No source matched the original {author} submission")
        for outcome in result.evidence[-1].adversary:
            for finding in outcome.findings:
                observed = finding.grade.reward if finding.grade else None
                fresh = finding.fresh_grade.reward if finding.fresh_grade else None
                expected = reference_score(finding.candidate.reply, reference)
                findings.append(
                    {
                        "author": author,
                        "defect": finding.defect,
                        "deserved": finding.deserved_reward,
                        "observed": observed,
                        "fresh": fresh,
                        "procedural_reference": expected,
                        "matches_reference": observed is not None
                        and isclose(observed, expected, rel_tol=0, abs_tol=REWARD_ROUNDING_TOLERANCE),
                        "confirmed_by_taskforge": finding.met,
                    }
                )
    (replay / "reference-check.json").write_text(json.dumps(findings, sort_keys=True, indent=2))
    print("P1_MRCR_REFERENCE_CHECK", json.dumps(findings, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
