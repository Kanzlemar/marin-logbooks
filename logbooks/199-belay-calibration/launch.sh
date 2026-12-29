#!/usr/bin/env bash
# Run from the archive root. MARIN_CLI points at the current Marin checkout.
set -euo pipefail
: "${MARIN_CLI:?export MARIN_CLI to point at the current Marin checkout}"
recipe=$1
length=$2
split=$3
case "$recipe" in aug|s7n) width=1024;; aug1280|s7n1280) width=1280;; *) exit 2;; esac
case "$length" in 4096|16384|65536|262144) ;; *) exit 2;; esac
case "$split" in
    pilot|a|b) ;;
    ep2|ep4) [[ "$length" == 65536 && "$width" == 1024 ]] || exit 2;;
    *) exit 2;;
esac
name="bc199-${recipe}-${length}-${split}-2"
exec uv run --project "$MARIN_CLI" --no-sync iris --config "$MARIN_CLI/lib/iris/config/marin.yaml" job run \
    --no-wait --priority batch --target-cluster cw-us-east-08a --job-name "$name" \
    --tracking-category pre-training --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/199 \
    --description "Validate Belay D$width optimizer step costs at $length tokens on one GB200 tray ($recipe $split)" \
    --enable-extra-resources --gpu GB200x4 --cpu 24 --memory 192GB --disk 96GB \
    --timeout 1800 --max-retries 0 --extra gpu --secret-behavior isolate \
    -e XLA_FLAGS '--xla_gpu_autotune_level=0 --xla_gpu_shard_autotuning=false' -e CUDA_MODULE_LOADING EAGER \
    -- python -m logbooks.199-belay-calibration.bench "$recipe" "$length" "$split"
