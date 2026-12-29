# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Time complete D1024 and D1280 optimizer updates on a single GB200 tray for logbook 199."""

import argparse
import dataclasses
import json
import math
import statistics
import tempfile
import time

import jax
import jax.numpy as jnp
import jmp
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import NamedSharding, PartitionSpec
from levanter.checkpoint import load_checkpoint, save_checkpoint
from levanter.data.text.examples import GrugLmExample
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.fast_track import belay_s7, launch, train
from experiments.grug.fast_track.heuristic import MoeHeuristic

TOKENS = 1_048_576
GPUS = 4
LENGTHS = (4096, 16384, 65536, 262144)
HORIZONS = {"s7n": 39210, "aug": 37890, "s7n1280": 20023, "aug1280": 67576}
STEPS = {"pilot": 37, "a": 128, "b": 128, "ep2": 37, "ep4": 37}
WARMUP = 5


def configuration(recipe: str, length: int):
    width = 1280 if recipe.endswith("1280") else 1024
    base = launch._h100_ladder_model(launch._h100_ladder_rung(f"d{width}"))
    model = dataclasses.replace(base, max_seq_len=length)
    settings = MoeHeuristic().build_optimizer_config(
        num_train_steps=HORIZONS[recipe], batch_size=1024 if recipe == "s7n1280" else 256, hidden_dim=width, seq_len=4096
    )
    if recipe.startswith("s7n"):
        flags = belay_s7.recipe_args(belay_s7.Ladder.S7N, "d1280L16" if width == 1280 else "d1024")

        def options(flag: str) -> dict[str, str]:
            return dict(flags[i + 1].split("=", 1) for i, key in enumerate(flags) if key == flag)

        model = launch._apply_settings(model, options("--model-set"))
        settings = launch._apply_settings(settings, options("--opt-set"))
    return model, settings


def emit(kind: str, **values):
    print("BELAY199 " + json.dumps(dict(event=kind, **values), allow_nan=False), flush=True)


def roundtrip(leaves, mesh, step: int):
    """Measure synchronous local I/O and verify every restored shard before resuming."""
    with tempfile.TemporaryDirectory(prefix="belay199-") as path:
        start = time.perf_counter()
        save_checkpoint(leaves, step, path)
        saved = time.perf_counter()
        restored = jax.block_until_ready(load_checkpoint(leaves, path, mesh=mesh))
        loaded = time.perf_counter()
        for old, new in zip(leaves, restored, strict=True):
            if old.dtype != new.dtype or old.shape != new.shape or old.sharding != new.sharding:
                raise ValueError("Restored array metadata changed")
            for a, b in zip(old.addressable_shards, new.addressable_shards, strict=True):
                if a.index != b.index or not np.array_equal(a.data, b.data):
                    raise ValueError("Restored state differs from saved state")
    emit("roundtrip", step=step, save=saved - start, load=loaded - saved, verify_cleanup=time.perf_counter() - loaded)
    return restored


def benchmark(recipe: str, length: int, split: str):
    model, settings = configuration(recipe, length)
    train._apply_runtime_defaults(
        inline_watch_enabled=False,
        ragged_transport=train.RaggedTransport.ONE_SHOT if recipe.startswith("s7n") else None,
        processes_per_task=1,
    )
    jax.config.update("jax_softmax_custom_jvp", True)
    jax.config.update("jax_threefry_partitionable", True)
    devices = jax.local_devices()
    if len(devices) != GPUS or jax.process_count() != 1 or any("GB200" not in dev.device_kind for dev in devices):
        raise ValueError(f"Expected a single 4 x GB200 task, got {devices}")
    seed = {"pilot": 101, "a": 102, "b": 103, "ep2": 101, "ep4": 101}[split]
    emit("start", recipe=recipe, length=length, split=split, seed=seed, gpus=GPUS, tokens=TOKENS, jax=jax.__version__)
    experts = 2 if split == "ep2" else GPUS
    mesh = compact_grug_mesh(expert_axis_size=experts, replica_axis_size=1)
    with set_mesh(mesh):
        optimizer = settings.build(HORIZONS[recipe])
        policy = jmp.Policy(param_dtype=jnp.float32, compute_dtype=jnp.bfloat16, output_dtype=jnp.float32)
        step = train._make_train_step(optimizer, policy, z_loss_weight=1e-4)

        @jax.jit
        def initialize(key):
            return train.initial_state(model, optimizer=optimizer, mp=policy, key=key)

        state = jax.block_until_ready(initialize(jax.random.PRNGKey(seed)))
        leaves, tree = jax.tree.flatten(state)
        forward = float(train.forward_flops_per_token(state.params))
        del state
        update = train._flat_train_step(step, tree)
        sharding = NamedSharding(mesh, PartitionSpec(train._BATCH_AXES, None))
        rng = np.random.default_rng(seed)
        batches = []
        for _ in range(8):
            values = rng.integers(0, model.vocab_size, size=(TOKENS // length, length), dtype=np.int32)
            mask = np.ones(values.shape, dtype=np.float32)
            mask[:, -1] = 0
            tokens, weights, segments = [jax.device_put(v, sharding) for v in (values, mask, np.zeros_like(values))]
            batches.append(GrugLmExample(tokens, weights, train.AttentionMask.causal().with_segment_ids(segments)))
        jax.block_until_ready(batches)
        emit("ready", forward=forward)
        times = []
        for index in range(STEPS[split]):
            if index == 18 and split in ("ep2", "ep4"):
                leaves = roundtrip(leaves, mesh, index)
            start = time.perf_counter()
            leaves, metrics, _ = jax.block_until_ready(update(leaves, batches[index % len(batches)]))
            elapsed = time.perf_counter() - start
            loss = float(metrics["train/loss"])
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite loss at step {index}")
            times.append(elapsed)
            emit("step", index=index, seconds=elapsed, loss=loss)
        emit(
            "complete",
            updates=len(times),
            median=statistics.median(times[WARMUP:]),
            total=sum(times),
            peak_bytes=[dev.memory_stats().get("peak_bytes_in_use") for dev in devices],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=HORIZONS)
    parser.add_argument("length", type=int, choices=LENGTHS)
    parser.add_argument("split", choices=STEPS)
    args = parser.parse_args()
    benchmark(args.recipe, args.length, args.split)
