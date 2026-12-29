#!/usr/bin/env bash
set -euo pipefail
mkdir -p scratch/instrument-replay/studio
run_instrument_module() {
    docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work:ro" -v "$PWD/scratch/instrument-replay:/out" -v "$HOME/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct:/weights:ro" -w /work --entrypoint python3 nvcr.io/nvidia/vllm:25.12.post1-py3 -u -m experiments.post_training.instrument_curriculum."$@"
}
run_instrument_module encode /weights/snapshots /out/states.pt
run_instrument_module audit /weights/snapshots /out/states.pt
run_instrument_module trial /out
run_instrument_module calibrate /out/states.pt
run_instrument_module encode /weights/snapshots /out/studio/states.pt studio
run_instrument_module trial /out/studio 0.05
run_instrument_module encode /weights/snapshots /out/studio/probe.pt probe
run_instrument_module replicate /out/studio
for directory in scratch/instrument-replay scratch/instrument-replay/studio; do
    OPENBLAS_NUM_THREADS=1 uv run --no-project --with numpy python -m experiments.post_training.instrument_curriculum.analysis "$directory"
done
