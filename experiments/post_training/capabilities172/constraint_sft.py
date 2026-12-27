# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched, assistant-only SFT on the released Snowball policy."""

import json
from dataclasses import dataclass, replace

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.capabilities172 import constraint_sft_data, transfer_client
from experiments.post_training.capabilities172.constraint_sft_data import Message, StateArm
from experiments.post_training.snowball_sft import OPENTHOUGHTS_SPEC, snowball_resources
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTPreset, main

DATA_VERSION = "2026.12.26.1"
TRAIN_VERSION = "2026.12.26.2"
STATE_VERSION = "2026.12.27.1"
SEED = 17226
BATCH = 64
UPDATES = 16


@dataclass(frozen=True)
class Cards:
    output_path: str
    seed: int
    count: int
    restated: bool

    def examples(self) -> list[list[Message]]:
        return constraint_sft_data.examples(self.seed, self.count, self.restated)


@dataclass(frozen=True)
class StateCards:
    output_path: str
    seed: int
    count: int
    arm: StateArm

    def examples(self) -> list[list[Message]]:
        return constraint_sft_data.state_examples(self.seed, self.count, self.arm)


def write_cards(config: Cards | StateCards) -> Artifact:
    """Generate matched records in the training region."""
    rows = config.examples()
    path = StoragePath(config.output_path)
    path.mkdirs()
    (path / "cards.jsonl").write_text("".join(json.dumps({"messages": r}, ensure_ascii=False) + "\n" for r in rows))
    return Artifact(path=config.output_path)


def preset(restated: bool) -> SFTPreset:
    arm = "reminder" if restated else "history"

    def build_config(ctx: StepContext) -> Cards:
        return Cards(ctx.output_path, SEED, BATCH * UPDATES, restated)

    data = ArtifactStep(
        name=f"documents/ih172/cards-{arm}",
        version=DATA_VERSION,
        artifact_type=Artifact,
        run=write_cards,
        build_config=build_config,
    )
    return _training_preset(arm, data, TRAIN_VERSION)


def state_preset(arm: StateArm) -> SFTPreset:
    def build_config(ctx: StepContext) -> StateCards:
        return StateCards(ctx.output_path, SEED, BATCH * UPDATES, arm)

    data = ArtifactStep(
        name=f"documents/ih172/cards-{arm}",
        version=STATE_VERSION,
        artifact_type=Artifact,
        run=write_cards,
        build_config=build_config,
    )
    return _training_preset(arm.value, data, STATE_VERSION)


def _training_preset(arm: str, data: ArtifactStep[Artifact], version: str) -> SFTPreset:
    model = OPENTHOUGHTS_SPEC.model
    if not isinstance(model, HFModel):
        raise TypeError("Requires the Snowball HF initializer")
    spec = replace(
        OPENTHOUGHTS_SPEC,
        name=f"checkpoints/ih172/cards-{arm}",
        version=version,
        model=replace(model, model_ref=f"{transfer_client.BASE_MODEL}@{transfer_client.BASE_REVISION}"),
        datasets=[ArtifactDatasetSpec("cards", data, "cards.jsonl", 1.0)],
        seq_len=1024,
        pack=False,
        batch_size=BATCH,
        num_train_steps=UPDATES,
        env_vars=(("WANDB_MODE", "offline"),),
        optimizer=replace(OPENTHOUGHTS_SPEC.optimizer, learning_rate=2e-6),
    )
    resources = replace(snowball_resources(4), preemptible=True)
    return SFTPreset(arm, spec, resources)


if __name__ == "__main__":
    main([preset(False), preset(True), *(state_preset(arm) for arm in StateArm)])
