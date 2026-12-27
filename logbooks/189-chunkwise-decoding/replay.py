# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Align dense control losses with the hybrids' 256-token grid on a CUDA device."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.chunkwise_decoder.belay_paired_losses import score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    first = np.arange(1, 4096) % 256 < 8
    with TemporaryDirectory() as scratch:
        output = Path(scratch) / "losses.npz"
        for checkpoint in args.checkpoints:
            score(checkpoint, args.holdout, output)
            with np.load(output) as losses:
                early = np.mean([losses[k][:, first].mean(dtype=np.float64) for k in losses.files])
            print(checkpoint.name, early)


if __name__ == "__main__":
    main()
