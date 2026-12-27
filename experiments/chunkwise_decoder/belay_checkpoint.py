# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep one resumable optimizer checkpoint per arm across Iris attempts."""

from dataclasses import dataclass
from pathlib import Path

import torch
from rigging.filesystem.storage_path import StoragePath


@dataclass(frozen=True)
class Checkpoint:
    remote: StoragePath
    local: Path

    def fetch(self) -> None:
        self.local.unlink(missing_ok=True)
        if self.remote.exists():
            self.remote.download_to(str(self.local))

    def read(self, recipe: dict) -> dict | None:
        if not self.local.is_file():
            return None
        state = torch.load(self.local, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError(f"Checkpoint recipe differs in {self.remote}")
        return state

    def write(self, state: dict) -> None:
        torch.save(state, self.local)
        if self.remote.is_local:
            self.remote.parent.mkdirs()
            temporary = self.remote.parent / f"{self.remote.name}.partial"
            temporary.upload_from(str(self.local))
            temporary.rename(self.remote)
        else:
            self.remote.upload_from(str(self.local))
        self.local.unlink()
