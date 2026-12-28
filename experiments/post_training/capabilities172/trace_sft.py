# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teach concise calculations on new synthetic questions with verifiable solutions."""

import hashlib
import json
import random

import click
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.capabilities172 import compact_sft, trace_code, trace_discrete, trace_math, trace_search
from experiments.sft.launcher import SFTPreset, SFTSpec

VERSION = "2026.12.28.1"
PER_FAMILY = 512
GENERATORS = (trace_math.examples, trace_code.examples, trace_discrete.examples)
UPDATES = PER_FAMILY * len(GENERATORS) // compact_sft.BATCH


PINS = {
    "short": "eccadaa903e04ae7d11eda1574c5d99ba1e9847d82bcecc5048f559e23fb304a",
    "random": "6295366110ff4bd51d4ef950859ee12ff17433a4ef0d67f6985c0f497b673dab",
}
MIX_SIZE = 1024
MIX_VERSIONS = {
    "mixed": "2026.12.28.2",
    "search": "2026.12.28.3",
    "rate": "2026.12.28.4",
    "anchor": "2026.12.28.5",
    "selective": "2026.12.28.6",
    "layers": "2026.12.28.7",
    "ratio": "2026.12.28.8",
}
WORKING_HEADER = "We compute:\n"


def documents() -> bytes:
    """Interleave equal numbers of arithmetic, program execution and discrete examples."""
    examples = [item for generate in GENERATORS for item in generate(PER_FAMILY)]
    if len({q for q, _, _ in examples}) != compact_sft.BATCH * UPDATES:
        raise ValueError("Expected one full pass over distinct questions")
    random.Random("trace28-v1").shuffle(examples)
    return encode_examples(examples)


def encode_examples(examples: list[tuple[str, str, str]]) -> bytes:
    lines = []
    for question, working, answer in examples:
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "reasoning_content": working, "content": answer},
        ]
        lines.append(json.dumps({"messages": messages, "chat_template_kwargs": {"enable_thinking": True}}))
    return ("\n".join(lines) + "\n").encode()


def mixed_documents(source: str, arm: str) -> bytes:
    """Combine natural practice reasoning with detailed code traces and concise discrete solutions."""
    rows = compact_sft.practice_rows(source, PINS)["short"]
    # The pilot's order-edit tasks alone have a system message.
    natural = [r["messages"] for r in rows if len(r["messages"]) == 2]
    rng = random.Random("trace28-mixed")
    examples = [
        (question["content"], reply["reasoning_content"], reply["content"])
        for question, reply in rng.sample(natural, MIX_SIZE // 4)
    ]
    synthetic = trace_code.worked_programs(MIX_SIZE // 4)
    if arm == "mixed":
        synthetic.extend(trace_discrete.examples(MIX_SIZE // 2))
    elif arm == "ratio":
        synthetic.extend(trace_search.examples(MIX_SIZE // 4, trace_search.Counting.LAYERS, trace_search.Packing.RATIO))
    elif arm == "layers":
        synthetic.extend(trace_search.examples(MIX_SIZE // 4, trace_search.Counting.LAYERS))
    elif arm in {"search", "rate", "anchor", "selective"}:
        synthetic.extend(trace_search.examples(MIX_SIZE // 4))
    else:
        raise ValueError(f"Unknown mixed recipe: {arm}")
    if arm in {"selective", "layers", "ratio"}:
        synthetic = [(q, WORKING_HEADER + working, answer) for q, working, answer in synthetic]
    examples.extend(synthetic)
    if len({q for q, _, _ in examples}) != MIX_SIZE:
        raise ValueError("Repeated practice prompt in mixed training")
    rng.shuffle(examples)
    if arm == "anchor":
        examples = [(q, WORKING_HEADER + working, answer) for q, working, answer in examples]
    return encode_examples(examples)


def _stage(*, digest: str, output: str, arm: str, source: str | None = None) -> None:
    raw = documents() if source is None else mixed_documents(source, arm)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Training examples differ from the verified local documents")
    path = StoragePath(output)
    path.mkdirs()
    (path / compact_sft.TRAIN_FILE).write_bytes(raw)


def preset(digest: str) -> SFTPreset[SFTSpec]:
    """Bind the generated dataset and training run to the preflight digest."""
    name = f"ih172/trace28-ledger/{digest}"
    data = apply(f"documents/{name}", _stage, version=VERSION, arm="ledger", digest=digest, output=OUT)
    return compact_sft.training_preset(
        "ledger", name, data, version=VERSION, seq_len=1024, updates=UPDATES, learning_rate=2e-6
    )


def mixed_preset(digest: str, arm: str) -> SFTPreset[SFTSpec]:
    """Train a fresh release initializer, pinning both input files and the rendered mixture."""
    name = f"ih172/trace28-{arm}/{digest}"
    version = MIX_VERSIONS[arm]
    pair = hashlib.sha256("".join(PINS[a] for a in compact_sft.ARMS).encode()).hexdigest()
    source = ArtifactStep.adopt(
        f"inputs/ih172/{pair}", compact_sft.VERSION, source="documents", read_only=True, config=PINS
    )
    data = apply(f"documents/{name}", _stage, version=version, arm=arm, source=source, digest=digest, output=OUT)
    return compact_sft.training_preset(
        arm,
        name,
        data,
        version=version,
        seq_len=2048,
        updates=MIX_SIZE // compact_sft.BATCH,
        learning_rate=2.5e-6 if arm in {"rate", "anchor", "selective", "layers", "ratio"} else 1.25e-6,
    )


@click.group()
def cli():
    """Check or train the synthetic compact reasoning policy."""


@cli.command()
@click.option("--tokenizer", type=click.Path(exists=True, file_okay=False), default="scratch/tokenizer")
@click.option("--practice", type=click.Path(exists=True, file_okay=False))
@click.option("--arm", type=click.Choice(["ledger", *MIX_VERSIONS]))
def preflight(tokenizer: str, practice: str | None, arm: str | None):
    """Render all examples through the training template before launch."""
    if arm is None:
        arm = "ledger" if practice is None else "mixed"
    if (arm == "ledger") != (practice is None):
        raise click.UsageError("Supply --practice exactly for recipes that include sampled practice examples")
    raw = documents() if practice is None else mixed_documents(practice, arm)
    digest = hashlib.sha256(raw).hexdigest()
    spec = (preset(digest) if practice is None else mixed_preset(digest, arm)).recipe
    rows = [json.loads(line) for line in raw.splitlines()]
    stats = compact_sft.render_stats(spec, rows, ".", tokenizer, load_tokenizer(tokenizer), digest, arm)
    click.echo(json.dumps(stats))


@cli.command()
@click.argument("digest")
@click.option("--run", is_flag=True)
@click.option("--arm", type=click.Choice(["ledger", *MIX_VERSIONS]), default="ledger")
def train(digest: str, run: bool, arm: str):
    """Preview locally or run on an Iris coordinator after checking the dataset."""
    if len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
        raise click.ClickException("Supply the SHA-256 digest from preflight")
    if arm == "ledger" and hashlib.sha256(documents()).hexdigest() != digest:
        raise click.ClickException("Expected the verified digest for this revision")
    model = (preset(digest) if arm == "ledger" else mixed_preset(digest, arm)).model()
    StepRunner().run([model.step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
