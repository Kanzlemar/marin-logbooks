#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source_path=$1
gpu_count=$2
shift 2
scratch=$(mktemp -d -p /cache chunkwise-belay.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/data" "$IRIS_OUTPUT_DIR/metrics"
fsutil cp -r "$source_path" "$scratch/data"
python -m torch.distributed.run --standalone --nproc-per-node="$gpu_count" \
  -m experiments.chunkwise_decoder.belay_train \
  --data "$scratch/data/${source_path##*/}" --output "$IRIS_OUTPUT_DIR/metrics" \
  --eos 1 "$@"
