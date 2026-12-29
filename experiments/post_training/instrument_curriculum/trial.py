# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched bandit posttraining of an additive output head on frozen Llama states."""

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from .design import ACTIONS, CONFIRM, DISCOVERY, GROUP, RATE, K, S, graph, schedule
from .panels import COMPOSITIONS, N_EVAL, N_TRAIN, SKILLS


class Study:
    def __init__(self, cache: Path, ridge: float | None = None, probe: Path | None = None):
        data = torch.load(cache, map_location="cpu", weights_only=True)
        if probe is not None:
            extra = torch.load(probe, map_location="cpu", weights_only=True)
            assert torch.equal(data["head"], extra["head"])
            for key in ("features", "labels"):
                data[key] = torch.cat((data[key], extra[key]))
            data["sizes"].update({f"probe/{name}": size for name, size in extra["sizes"].items()})
        self.fingerprint = data["fingerprint"]
        x = data["features"].cuda().float()
        self.base = x @ data["head"].cuda().T
        # Center and scale using only the screening training prompts.
        center = x[: K * N_TRAIN].mean((0, 1))
        self.x = torch.nn.functional.normalize(x - center, dim=-1) * x.size(-1) ** 0.5
        if ridge is not None:
            sample = self.x[: K * N_TRAIN].flatten(0, 1)
            cov = sample.T @ sample / len(sample)
            scale = torch.linalg.cholesky(cov.cpu() + ridge * torch.eye(x.size(-1)))
            transformed = torch.linalg.inv(scale).cuda() @ self.x.flatten(0, 1).T
            self.x = torch.nn.functional.normalize(transformed.T.reshape_as(x), dim=-1) * x.size(-1) ** 0.5
        self.labels = data["labels"].cuda()
        self.slices = {}
        start = 0
        for name, size in data["sizes"].items():
            self.slices[name] = slice(start, start + size)
            start += size
        assert start == len(x)
        self.dim = x.size(-1)

    @torch.no_grad()
    def evaluate(self, head, split):
        groups = [span for key, span in self.slices.items() if key.startswith(f"{split}/")]
        start = groups[0].start
        count = len(groups)
        assert groups[-1].stop == start + N_EVAL * count
        subset = slice(start, start + N_EVAL * count)
        x = self.x[subset]
        first = (x[:, 0] @ head + self.base[subset, 0]).argmax(-1)
        row = torch.arange(len(x), device="cuda")
        chosen = x[row, 1 + first]
        second = (torch.bmm(chosen, head) + self.base[subset][row, 1 + first]).argmax(-1)
        success = (torch.stack((first, second), -1) == self.labels[subset]).all(-1)
        return success.view(len(head), count, N_EVAL)

    def train(self, order, panel, seeds, evaluate, mixed=False, checkpoints=1, rate=RATE):
        batches = schedule(order, seeds, mixed)
        np.testing.assert_array_equal(
            np.sort(batches, axis=None), np.sort(schedule(tuple(sorted(order)), seeds), axis=None)
        )
        batches = torch.as_tensor(batches, device="cuda") + self.slices[f"{panel}/exact"].start
        head = torch.zeros(len(seeds), self.dim, ACTIONS, device="cuda", requires_grad=True)
        optimizer = torch.optim.AdamW([head], lr=rate, weight_decay=0, fused=True)
        # Pair the sampling noise by prompt identity even when the prompt moves.
        noise = torch.stack(
            [
                torch.empty(K * N_TRAIN, GROUP, 2, ACTIONS, device="cuda")
                .exponential_(generator=torch.Generator(device="cuda").manual_seed(10000 + seed))
                .log_()
                .neg_()
                for seed in seeds
            ]
        )
        scores, rewards = [], []
        offset = self.slices[f"{panel}/exact"].start
        seed_idx = torch.arange(len(seeds), device="cuda")[:, None]
        for step, ids in enumerate(batches.unbind(1), 1):
            eps = noise[seed_idx, ids - offset]
            x = self.x[ids]
            logits = torch.bmm(x.flatten(1, 2), head).view(*x.shape[:-1], ACTIONS) + self.base[ids]
            first = logits[:, :, :1, :].expand(-1, -1, GROUP, -1)
            first_key = (first.detach() + eps[..., 0, :]).argmax(-1)
            second = logits.gather(2, (1 + first_key).unsqueeze(-1).expand(-1, -1, -1, ACTIONS))
            second_key = (second.detach() + eps[..., 1, :]).argmax(-1)
            chosen = torch.stack((first_key, second_key), dim=-1)
            match = chosen == self.labels[ids].unsqueeze(2)
            reward = 0.5 * match.float().mean(-1) + 0.5 * match.all(-1).float()
            advantage = reward - reward.mean(-1, keepdim=True)
            logp = torch.stack((first, second), dim=-2).log_softmax(-1)
            joint = logp.gather(-1, chosen.unsqueeze(-1)).squeeze(-1).sum(-1)
            loss = -(advantage * joint).mean((1, 2)).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            rewards.append(reward.mean((1, 2)))
            if step % (batches.size(1) // checkpoints) == 0:
                scores.append(self.evaluate(head, evaluate))
        self.head = head.detach()
        return torch.stack(scores).cpu().numpy(), torch.stack(rewards).cpu().numpy()


def main(directory: Path, ridge: float | None = None):
    study = Study(directory / "states.pt", ridge)
    practice = "practice/exact" in study.slices
    start = torch.zeros(1, study.dim, ACTIONS, device="cuda")
    dev = study.evaluate(start, "development").cpu().numpy()[0]
    train = []
    for i in S:
        scores, _ = study.train((i,), "screen", DISCOVERY, "development")
        train.append(scores[0])
        print("screen", SKILLS[i], scores.mean((0, 1, 3)), flush=True)
    screen = np.stack(train, axis=1)
    gains = screen.mean(-1) - dev.mean(-1)
    order, edges = graph(gains)
    print("baseline", dev.mean(-1), "gains", gains.mean(0), "order", order, "edges", edges, flush=True)
    (directory / "prediction.json").write_text(json.dumps(dict(order=order, edges=edges, data=study.fingerprint)))
    np.savez_compressed(directory / "screen.npz", base=dev, screen=screen)
    # Evaluate *every* two-skill order so unsupported edges also have a control.
    paired = {}
    for i, j in permutations(S, 2):
        scores, _ = study.train((i, j), "course", CONFIRM, "validation", checkpoints=8)
        paired[f"p{i}{j}"] = scores[-1]
        # After exactly one quarter of the target block, compare competing sources.
        paired[f"early{i}{j}"] = scores[4, :, j]
        print("pair", i, j, scores[-1][:, [i, j]].mean(), flush=True)
    np.savez_compressed(directory / "pairs.npz", **paired)
    base = study.evaluate(start, "test").cpu().numpy()[0]
    print("held out", base.mean(-1), flush=True)
    results = dict(base=base)
    if practice:
        results["practice"] = study.evaluate(start, "practice").cpu().numpy()[0]
    for i in S:
        scores, _ = study.train((i,), "course", CONFIRM, "test")
        results[f"single{i}"] = scores[0]
        if practice:
            results[f"learn{i}"] = study.evaluate(study.head, "practice").cpu().numpy()
    for name, sequence in (("first", order), ("reverse", order[::-1]), ("uniform", S)):
        scores, rewards = study.train(sequence, "course", CONFIRM, "test", mixed=name == "uniform", checkpoints=12)
        results[name] = scores
        if practice:
            results[name + "_practice"] = study.evaluate(study.head, "practice").cpu().numpy()
        results[name + "_reward"] = rewards
        print(name, scores[:, :, K : K + len(COMPOSITIONS)].mean((1, 2, 3)), flush=True)
    np.savez_compressed(directory / "test.npz", **results)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(float, sys.argv[2:]))
