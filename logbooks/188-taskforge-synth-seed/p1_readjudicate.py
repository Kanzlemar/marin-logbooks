# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Revalidate affected P1 submissions under the family-specific adversary policy."""

import argparse
import asyncio
import json
import os
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive, setup_pi
from p1_driver import COUNT, write_adversary_policy
from p1_monitor import snapshot
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key
from taskforge.model.controls import CONTROLS
from taskforge.model.review import Abandon, Accept, BandOutcome, BandRules, DifficultyUse, Incomplete, Modify
from taskforge.model.workpiece import Terminal, Workpiece
from taskforge.policy import load_policy
from taskforge.stages.rules import assess


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2))


def adjudication_band():
    base = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults"))
    return BandRules(
        base.setting("band.low", float),
        base.setting("band.high", float),
        frozenset({BandOutcome.IN_BAND}),
        DifficultyUse.MEASUREMENT,
    )


def only_adversary(workpiece: Workpiece, band: BandRules) -> bool:
    if workpiece.submission is None or not workpiece.evidence or not workpiece.decisions:
        return False
    evidence = workpiece.evidence[-1]
    if evidence.task_digest != workpiece.submission.digest or not evidence.adversary:
        return False
    original = assess(evidence, band)
    if not isinstance(assess(replace(evidence, adversary=()), band), Accept):
        return False
    last = workpiece.decisions[-1]
    if isinstance(original, Incomplete) and isinstance(last, Incomplete):
        return workpiece.terminal is Terminal.HELD and set(last.reasons) == set(original.reasons)
    if isinstance(original, Modify) and isinstance(last, Abandon):
        return (
            workpiece.terminal is Terminal.ABANDONED
            and last.reasons[0].startswith("budget.max_modify_rounds exhausted")
            and set(last.reasons[1:]) == set(original.findings)
        )
    return False


def nonce_in_final_user_turn(proposal: str) -> bool:
    evidence = read(StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json"))
    final = evidence["transcript"][-1]
    return final["role"] == "user" and f"Prefix the copied response with {evidence['nonce']}" in final["content"]


def stage_replay(root, candidates, target):
    runs = root / "p1/chat-v1"
    band = adjudication_band()
    selected = {}
    baseline = defaultdict(Counter)
    terminal = {}
    snapshot(root, "chat", terminal)
    for manifest in sorted((root / "p1/driver-inputs/chat/*/sample.json").glob(), key=str):
        cohort = manifest.parent.name
        author = "deepseek" if "-deepseek-" in cohort else "mistral"
        for item in read(manifest)["sample"]:
            proposal = item["proposal"]
            key = input_key(proposal)
            family = key.parts[0]
            if family not in candidates:
                continue
            folder = runs / cohort / str(key)
            status = terminal.get(str(folder / "status.json"), (None, None))[0]
            baseline[family][status or "nonterminal"] += 1
            if status not in (Terminal.HELD, Terminal.ABANDONED):
                continue
            original = folder / "workpiece.json"
            workpiece = WORKPIECE.validate_json(original.read_bytes())
            if family != "mrcr" and not only_adversary(workpiece, band):
                continue
            submission = workpiece.submission
            if submission is None or workpiece.terminal != status:
                raise ValueError(f"Replay candidate has no stable submission: {original}")
            path = target / "inputs" / family / f"{key.name}.task.json"
            if str(path) in selected:
                raise ValueError(f"Duplicate replay candidate: {path}")
            row = {
                "family": family,
                "author_role": author,
                "proposal": proposal,
                "original_workpiece": str(original),
                "original_terminal": status,
                "original_digest": submission.digest,
            }
            if family == "mrcr":
                row["nonce_in_final_user_turn"] = nonce_in_final_user_turn(proposal)
                if not row["nonce_in_final_user_turn"]:
                    raise ValueError(f"MRCR seed lacks its final nonce instruction: {proposal}")
            path.write_text(submission.task.model_dump_json())
            controls = path.parent / (path.name.removesuffix(".task.json") + ".controls.json")
            controls.write_bytes(CONTROLS.dump_json(submission.controls))
            selected[str(path)] = row
    if "mrcr" in candidates and sum(row["family"] == "mrcr" for row in selected.values()) != COUNT:
        raise ValueError(f"The original MRCR wave must supply its {COUNT} held submissions")
    write(target / "original-outcomes.json", baseline)
    write(target / "selection.json", selected)
    return selected


def stage_interrupted(receipt, families, target):
    selected = {}
    for record in read(receipt):
        proposal = record["proposal"]
        family = record["family"]
        if family not in families or record["has_submission"] or proposal in selected:
            raise ValueError(f"Unexpected interrupted proposal: {proposal}")
        author = "deepseek" if "-deepseek-" in record["cohort"] else "mistral"
        selected[proposal] = {
            "family": family,
            "author_role": author,
            "proposal": proposal,
            "original_workpiece": record["workpiece"],
            "original_terminal": Terminal.HELD,
            "original_digest": None,
        }
    write(target / "selection.json", selected)
    return selected


def check_missing_pi(target):
    report_path = target / "receipt.json"
    previous = read(report_path)
    for entry in previous["tasks"]:
        if entry["terminal"] != Terminal.HELD:
            continue
        workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        reasons = getattr(workpiece.decisions[-1], "reasons", ()) if workpiece.decisions else ()
        if not any("Install Pi on the worker" in reason for reason in reasons):
            raise ValueError(f"An independent hold remains in {entry['workpiece']}")
    preserved = target / "receipt-before-pi-retry.json"
    if not preserved.exists():
        preserved.write_text(report_path.read_text())


def report(target, selected, receipt, families):
    summaries = defaultdict(Counter)
    outcomes = []
    for manifest in (target / "driver-inputs/*/sample.json").glob():
        for item in read(manifest)["sample"]:
            source = item["proposal"]
            entry = selected[source]
            if entry["family"] not in families:
                continue
            path = target / manifest.parent.name / str(input_key(source)) / "workpiece.json"
            updated = WORKPIECE.validate_json(path.read_bytes())
            if updated.terminal is None or any(evidence.adversary for evidence in updated.evidence):
                raise ValueError(f"Replay is unfinished or exercised the adversary: {path}")
            difficulty = updated.difficulty
            counts = summaries[entry["family"]]
            counts[f"original:{entry['original_terminal']}"] += 1
            counts[str(updated.terminal)] += 1
            counts[f"difficulty:{difficulty.band.name if difficulty else 'UNMEASURED'}"] += 1
            digest = updated.submission.digest if updated.submission is not None else None
            if entry["original_digest"] is None:
                counts["authored_submissions"] += digest is not None
            else:
                counts["revised_submissions"] += digest != entry["original_digest"]
            outcomes.append(
                {
                    **entry,
                    "workpiece": str(path),
                    "final_digest": digest,
                    "terminal": updated.terminal,
                    "difficulty": None
                    if difficulty is None
                    else {
                        "counterpart_pass_rate": difficulty.counterpart_pass_rate,
                        "band": difficulty.band.name,
                        "measured_trials": difficulty.measured_trials,
                    },
                }
            )
    expected = sum(entry["family"] in families for entry in selected.values())
    if len(outcomes) != expected:
        raise ValueError("Replay receipts do not cover the selected submissions")
    write(receipt, {"families": summaries, "tasks": outcomes})
    print("P1_READJUDICATION", json.dumps(summaries, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--chat-concurrency", type=int, default=4)
    parser.add_argument("--interruptions", help="Receipt of interrupted proposals to author from the original seeds")
    parser.add_argument("--resume-missing-pi", action="store_true", help="Retry held replay slots missing worker Pi")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Seal the replay inputs without running inference")
    mode.add_argument("--prepared", action="store_true", help="Run the sealed replay inputs")
    mode.add_argument("--report-to", type=StoragePath, help="Write a receipt for terminal families from a sealed replay")
    args = parser.parse_args()
    families = set(args.families or ADVERSARY_BYPASS_FAMILIES) - set(args.exclude)
    if not families or families - ADVERSARY_BYPASS_FAMILIES or args.chat_concurrency < 1:
        parser.error("Use eligible families and positive concurrency")
    if (args.resume_missing_pi and not args.prepared) or (args.interruptions and not args.prepare):
        parser.error("Pi retries require sealed inputs. Interrupted proposals require --prepare first.")
    root, target = StoragePath(args.root), StoragePath(args.output)
    if args.report_to is not None:
        report(target, read(target / "selection.json"), args.report_to, families)
        return
    write_adversary_policy(root)
    if args.prepared:
        selected = read(target / "selection.json")
    elif args.interruptions:
        selected = stage_interrupted(StoragePath(args.interruptions), families, target)
    else:
        selected = stage_replay(root, families, target)
    groups = defaultdict(list)
    for source, entry in selected.items():
        family, author = entry["family"], entry["author_role"]
        if family not in families or author not in ("deepseek", "mistral"):
            raise ValueError(f"Unexpected family or author in the prepared replay: {source}")
        groups[family, author, None].append(source)
    counts = Counter(entry["family"] for entry in selected.values())
    print("P1_READJUDICATION_SELECTED", len(selected), json.dumps(counts, sort_keys=True), flush=True)
    if args.prepare:
        return
    if groups:
        os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
        with TemporaryDirectory(prefix="taskforge-188-readjudicate-") as directory:
            work = Path(directory)
            if args.resume_missing_pi:
                check_missing_pi(target)
                setup_pi(work)
            asyncio.run(
                drive(
                    root,
                    target,
                    groups,
                    work,
                    "chat",
                    False,
                    args.resume_missing_pi,
                    None,
                    True,
                    stage="p1",
                    chat_concurrency=args.chat_concurrency,
                    adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                )
            )
    report(target, selected, target / "receipt.json", families)


if __name__ == "__main__":
    main()
