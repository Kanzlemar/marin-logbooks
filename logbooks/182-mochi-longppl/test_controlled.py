# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
import re

import pytest

from .controlled import CONDITIONS, Example, analyze, lookup_controls, write_panel


def _lookup():
    recent = (
        "\nReference 56789 has tracking number 777777777777."
        "\nReference 67890 has tracking number 888888888888."
        "\nReference 78901 has tracking number 999999999999."
        "\n\nReference 12345 has tracking number"
    )
    full = "Château.\nReference 12345 has tracking number 111111111111.\nOlder text." + recent
    decoy = full.replace("111111111111", "988888888888")
    return Example("lookup", "17", {"full": full, "4k": recent, "decoy": decoy}, " 111111111111", 8192, 4)


def test_lookup_counterfactual_preserves_values_and_positions_but_breaks_requested_binding():
    prompts = lookup_controls(_lookup()).prompts
    full = prompts["full"]
    pattern = rb"Reference (\d+) has tracking number (\d+)\."
    original = re.findall(pattern, full.encode())
    assert len(original) == 7
    assert prompts["decoy"] == full.replace("111111111111", "988888888888")
    assert "111111111111" not in prompts["4k"]
    for condition in ("swap", "placebo"):
        text = prompts[condition]
        pairs = re.findall(pattern, text.encode())
        assert text.endswith(prompts["4k"])
        assert sorted(k for k, v in pairs) == sorted(k for k, v in original)
        assert sum(k != prev for (k, _), (prev, _) in zip(pairs, original, strict=True)) == 2
        for _, value in original:
            assert text.encode().index(value) == full.encode().index(value)
        assert (dict(pairs)[b"12345"] == b"111111111111") == (condition == "placebo")


def test_paired_differences_cancel_noise_and_preserve_tokenizer_specific_ppl(tmp_path):
    tasks = [Example("mrcr", "2-0-1", {c: c for c in CONDITIONS["mrcr"]}, "abc", 4300, 2), lookup_controls(_lookup())]
    panel = tmp_path / "panel.gz"
    digest = write_panel(panel, tasks)
    paths = []
    for i in (0, 1):
        path = tmp_path / f"model-{i}.jsonl"
        paths.append(path)
        with path.open("w") as out:
            for ex in tasks:
                rates = {"full": 1, "remove_needle": 2, "oracle": 1, "query": 3, "swap": 5 + i, "placebo": 2}
                for c, prompt in ex.prompts.items():
                    raw = ex.target.encode()
                    record = dict(
                        source=ex.source,
                        uid=ex.uid,
                        condition=c,
                        dataset_hash=digest,
                        target_hash=hashlib.sha256(raw).hexdigest(),
                        prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                        bits=len(raw) * rates.get(c, 4),
                        n_bytes=len(raw),
                        n_tokens=len(raw) * (i + 1),
                        distance=ex.distance,
                        needles=ex.needles,
                        greedy_exact=(c == "full") if ex.source == "lookup" else None,
                    )
                    out.write(json.dumps(record) + "\n")
    results = analyze(panel, paths)["results"]
    m1, m2 = results["mrcr"]["scores"]
    assert m1["levels"]["recovery"]["value"] == pytest.approx(0.5)
    assert m2["levels"]["ppl"]["full"]["value"] == pytest.approx(math.sqrt(2))
    assert m2["minus_first"]["recovery"]["high"] == pytest.approx(0)
    a, b = results["lookup"]["scores"]
    assert a["levels"]["full_exact"]["value"] == 1
    assert a["levels"]["swap_minus_placebo_bpb"]["value"] == pytest.approx(3)
    assert b["minus_first"]["swap_minus_placebo_bpb"]["low"] == pytest.approx(1)
