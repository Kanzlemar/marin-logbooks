# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a terminal Belay checkpoint on its exact Paloma evaluation coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.chunkwise_decoder.belay_model import BelayLM, Shape
from experiments.chunkwise_decoder.belay_train import batch_to_device, loss_by_token


@torch.inference_mode()
def score(checkpoint: Path, holdout: Path, output: Path):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    recipe = saved["recipe"]
    (terminal,) = [row for row in saved["evidence"] if row.get("terminal") and row.get("event") == "evaluation"]
    if terminal["step"] != saved["step"]:
        raise ValueError("Expected final evaluated weights")
    context, eos, vocab = (recipe[k] for k in ("context", "eos", "vocab"))
    manifest = json.loads((holdout / "manifest.json").read_text())
    domains = {k: v for k, v in manifest["files"].items() if k != "train"}
    selection = {k: (v["sha256"], min(v["rows"], 128)) for k, v in domains.items()}
    fingerprint = hashlib.sha256(json.dumps((context, eos, vocab, selection), sort_keys=True).encode()).hexdigest()
    if fingerprint != recipe["evaluation_fingerprint"] or fingerprint != terminal["evaluation_fingerprint"]:
        raise ValueError("Evaluation fingerprint differs from checkpoint")
    model = BelayLM(Shape(**recipe["shape"]), vocab, eos, context)
    model.load_state_dict(saved["model"])
    model = model.cuda().eval()
    result = {}
    for name, (digest, count) in sorted(selection.items()):
        path = holdout / f"{name}.npy"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Source mismatch for {name}")
        tokens = np.load(path, mmap_mode="r")[:count, :context]
        losses = []
        for start in range(0, count, 2):
            batch = batch_to_device(tokens[start : start + 2], context, torch.device("cuda"))
            with torch.autocast("cuda", torch.bfloat16):
                losses.append(loss_by_token(model(batch), batch).cpu().numpy())
        result[name] = np.concatenate(losses)
        mean = result[name].mean(dtype=np.float64)
        expected = terminal["paloma_domain_nll"][name]
        if not np.isfinite(result[name]).all() or abs(mean - expected) > 0.001:
            raise ValueError(f"{name} replay {mean:.6f}, expected {expected:.6f}")
        print(json.dumps(dict(event="domain", model=checkpoint.name, domain=name, loss=mean)), flush=True)
    np.savez(output, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.checkpoint, args.holdout, args.output)
