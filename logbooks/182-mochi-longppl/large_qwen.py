# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use one temporary eight-H100 worker to score raw continuations with the official FP8 model."""

import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import snapshot_download
from rigging.filesystem.buckets import filesystem_for
from transformers import PreTrainedTokenizerFast

from .launch import PANELS, PREFIX
from .qwen_worker import MAX_LEN

measure = import_module("logbooks.169-mochiko-context.measure")
REPO = "Qwen/Qwen3.5-397B-A17B-FP8"
REVISION = "ea5b4f81096f3901c91dea97f81324302495781d"
CHECKPOINT = f"{REPO}@{REVISION}"
CONDITIONS = ("4k", "64k", "full")


def prepare(path: str, tokenizer, conditions: list[str] | None) -> tuple[str, list]:
    """Tokenize exactly as for Qwen base and require full coverage without truncation."""
    digest, examples = measure.read_examples(path, 0, None)
    groups = measure.grouped_trials(tokenizer, examples, conditions)
    trials = [t for shape in sorted(groups) for t in groups[shape]]
    expected = sum(len(conditions or ex.prompts) for ex in examples)
    if len(trials) != expected or len({(t.example.uid, t.example.source, t.condition) for t in trials}) != expected:
        raise ValueError("Missing or duplicate trials")
    longest = max(t.max_visible_keys + 1 for t in trials)
    print("prepared", digest, len(trials), "maximum length", longest, flush=True)
    if longest > MAX_LEN:
        raise ValueError("Targets exceed the model context")
    return digest, trials


def publish(out: str, digest: str, trials: list, pairs: list) -> None:
    """Write a whole verified panel to the regional bucket."""
    rows = []
    for trial, (logps, greedy) in zip(trials, pairs, strict=True):
        if len(trial.target_ids) != len(logps) or len(greedy) != len(logps):
            raise ValueError("Wrong number of predictions")
        predicted = np.array(greedy) if trial.example.source == "lookup" else None
        row = measure._record(trial, np.array(logps), predicted, True)
        row.update(
            dataset_hash=digest,
            checkpoint=CHECKPOINT,
            stage="qwen",
            size="397B-A17B-FP8",
            qk=None,
            depth_ramp=0.0,
            uniform_ramp=0.0,
            query_adapter=None,
            adapter_sha256=None,
            log_scaling_n_floor=None,
            log_scaling_alpha=None,
            log_scaling_power=None,
        )
        rows.append(json.dumps(row, allow_nan=False))
    fs, key = filesystem_for(out)
    if fs.exists(key):
        raise FileExistsError(out)
    with fs.open(key, "wt") as stream:
        stream.write("\n".join(rows) + "\n")
    print("wrote", out, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", required=True)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(REPO, revision=REVISION)
    tokenizer.backend_tokenizer.normalizer = None
    panels = {"controls": prepare(args.controls, tokenizer, None)}
    for label, stem in PANELS.items():
        panels[label] = prepare(f"{PREFIX}/experiments/cg169/corpus/{stem}.jsonl.gz", tokenizer, list(CONDITIONS))
    with TemporaryDirectory() as temp:
        plan = Path(temp) / "inputs"
        scores = Path(temp) / "scores"
        with plan.open("x") as stream:
            for _, trials in panels.values():
                for t in trials:
                    stream.write(json.dumps([t.prompt_ids, t.target_ids]) + "\n")
        model = snapshot_download(
            REPO, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"]
        )
        print("loaded snapshot", CHECKPOINT, flush=True)
        worker = Path(__file__).with_name("qwen_worker.py")
        process = subprocess.run([args.worker_python, "-I", worker, model, plan, scores], check=False)
        if scores.exists():
            lines = scores.read_text().splitlines()
            for label, (digest, trials) in panels.items():
                if len(lines) < len(trials):
                    break
                publish(
                    f"{PREFIX}/experiments/lp182/scores/{args.job}-{label}.jsonl",
                    digest,
                    trials,
                    [json.loads(line) for line in lines[: len(trials)]],
                )
                lines = lines[len(trials) :]
            process.check_returncode()
            if lines or sum(len(t) for _, t in panels.values()) != len(scores.read_text().splitlines()):
                raise ValueError("Unexpected number of worker outputs")
        else:
            process.check_returncode()
            raise ValueError("Missing worker outputs")


if __name__ == "__main__":
    main()
