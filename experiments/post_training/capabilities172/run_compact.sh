#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
usage() {
    echo "Usage: run_compact.sh short|random preview|submit SHORT_SHA256 RANDOM_SHA256" >&2
    echo "       run_compact.sh ledger|mixed|search|rate|anchor|selective|layers|ratio preview|submit TRAINING_SHA256" >&2
    exit 2
}
[[ $# -ge 3 && $2 =~ ^(preview|submit)$ ]] || usage
unset HF_TOKEN WANDB_API_KEY
export MARIN_PREFIX=s3://marin-us-east-02a/tmp/ttl=7d/ih172-compact
case "$1" in
    short|random)
        [[ $# -eq 4 ]] || usage
        recipe=experiments.post_training.capabilities172.compact_sft
        args=(train "$1" "$3" "$4")
        name=ih172-compact-$1-${3:0:8}-${4:0:8}
        description="Compare shortest and random correct Snowball completions ($1 arm)"
        ;;
    ledger|mixed|search|rate|anchor|selective|layers|ratio)
        [[ $# -eq 3 ]] || usage
        recipe=experiments.post_training.capabilities172.trace_sft
        args=(train "$3" --arm "$1")
        name=ih172-trace28-train-$1-${3:0:12}
        description="Teach Snowball concise calculations ($1 arm)"
        ;;
    *) usage ;;
esac
uv run --no-sync python -m "$recipe" "${args[@]}"
if [[ $2 == preview ]]; then
    exit 0
fi
mkdir -p scratch/compact27
exec 9>scratch/compact27/training.lock
flock -n 9
jobs=$(uv run --no-sync iris --cluster=marin job list --prefix /dlwh/ih172-compact- --limit 500)
training=$(uv run --no-sync iris --cluster=marin job list --prefix /dlwh/ih172-trace28-train- --limit 500)
jobs="$jobs
$training"
active='^/dlwh/ih172-(compact-(short|random)|trace28-train-)[^ ]+[[:space:]]+(pending|building|running|assigned)[[:space:]]'
if grep -Fq "/dlwh/$name" <<<"$jobs" || grep -Eq "$active" <<<"$jobs"; then
    echo 'This compact job exists or another compact run is active. Check its status.' >&2
    exit 1
fi
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$name" \
    --target-cluster cw-rno2a --priority batch --cpu 4 --memory 16G --disk 25G \
    --enable-extra-resources --extra cpu --max-retries 0 --timeout 43200 \
    --tracking-category sft --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 \
    --description "$description" \
    --exclude '^scratch/' -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
    -- python -m "$recipe" "${args[@]}" --run
