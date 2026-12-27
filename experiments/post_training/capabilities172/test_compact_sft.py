# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
from marin.execution.lazy import materialized_config

from experiments.post_training.capabilities172 import compact_sft, compact_tasks


def _samples(trace: str) -> bytes:
    lines = []
    for task in compact_tasks.problems("train")[:512]:
        reply = {"role": "assistant", "content": task.target, "reasoning_content": trace}
        lines.append(json.dumps({"messages": [*task.messages, reply]}) + "\n")
    return "".join(lines).encode()


def test_training_stages_only_pinned_arm_and_isolates_changed_input(tmp_path: Path):
    source = tmp_path / "documents"
    source.mkdir()
    sample = {"short": _samples("Brief."), "random": _samples("A longer solution.")}
    for arm, data in sample.items():
        (source / f"{arm}.jsonl").write_bytes(data)
    pins = {arm: hashlib.sha256(data).hexdigest() for arm, data in sample.items()}
    training = compact_sft.preset("short", pins).model().step
    stage = training.deps[0]
    config = materialized_config(stage, str(tmp_path))
    stage.run(config)
    rows = [json.loads(line) for line in (Path(stage.path(str(tmp_path))) / "verified.jsonl").read_text().splitlines()]
    assert [row["messages"] for row in rows] == [json.loads(line)["messages"] for line in sample["short"].splitlines()]
    assert all(row["chat_template_kwargs"] == {"enable_thinking": True} for row in rows)

    changed = _samples("Different.")
    (source / "random.jsonl").write_bytes(changed)
    with pytest.raises(ValueError, match="SHA-256"):
        stage.run(config)
    updated = compact_sft.preset("short", {**pins, "random": hashlib.sha256(changed).hexdigest()}).model().step
    assert updated.path(str(tmp_path)) != training.path(str(tmp_path))
    assert updated.deps[0].path(str(tmp_path)) != stage.path(str(tmp_path))


def test_matching_rejects_reordered_prompts_and_wrong_answers():
    data = _samples("Reasoning.")
    lines = data.splitlines()
    with pytest.raises(ValueError, match="same order"):
        compact_sft.verified_rows({"short": data, "random": b"\n".join(reversed(lines))})

    row = json.loads(lines[0])
    row["messages"][-1]["content"] = "999999"
    lines[0] = json.dumps(row).encode()
    with pytest.raises(ValueError, match="exact answer"):
        compact_sft.verified_rows({"short": data, "random": b"\n".join(lines)})
