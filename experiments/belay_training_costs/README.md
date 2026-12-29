# Belay training costs

Run `uv run python -m experiments.belay_training_costs` for the analytic
[Gate 4 estimate](https://github.com/marin-community/marin/issues/13822).
By default each extension phase uses the base run’s model FLOP utilization
(MFU) and has no fixed launch cost.

## Price long context from timing pilots

Run `uv run python -m experiments.belay_training_costs --context-pilots pilots.json`.
Supply one JSON object per active context length for each run you want to
calibrate. The following file illustrates the format with **synthetic** timings.

```json
[
  {"run":"s7n-d1024","gpu":"GB200","gpus":8,"layout":"CP1 EP8","sequence_tokens":16384,"tokens_per_step":524288,"step_seconds":0.8,"launch_seconds":120,"launches":1},
  {"run":"s7n-d1024","gpu":"GB200","gpus":8,"layout":"CP1 EP8","sequence_tokens":65536,"tokens_per_step":524288,"step_seconds":1.2,"launch_seconds":120,"launches":1},
  {"run":"s7n-d1024","gpu":"GB200","gpus":8,"layout":"CP4 EP2","sequence_tokens":262144,"tokens_per_step":524288,"step_seconds":3.5,"launch_seconds":150,"launches":2}
]
```

Use an active rung or hero run key from [wandb_runs.json](wandb_runs.json). Each row defines
the forecast hardware and layout. Record precision, parallelism and any
other execution choices in `layout`. Use a separate file for a different
layout at the same run and length. The calculator cannot verify the layout
against an external launch.

For each phase, count global processed tokens per optimizer step across
all GPUs. For a short pilot, discard five warmup steps and take the median
wall time of the next 32 steps. Estimate `launch_seconds` from separate
short jobs as the median of allocated wall time minus steps times pilot
step duration. Use the same timer and save cadence for calibration and
prediction. Set this allowance to zero for a steady-state estimate.
Count each restart as another launch.

```text
GPU-hours = gpus × (phase_tokens / tokens_per_step × step_seconds
                    + launches × launch_seconds) / 3600
```

Phase tokens scale continuously with the base budget. Fixed launch costs
remain constant. Pilot prices replace the entire analytic context cost.
Unlisted runs keep analytic prices. To calibrate the hero comparison,
supply both `mfl-mp-qall` and `mfl-ov-nb`. Rung measurements apply only to
those rungs. The explicitly labeled analytic MFU sensitivity always uses
the FLOP model.

The CLI prices workload v1 with its fixed extension shares. For a different
schedule, call the Python API with a custom `Workload`. For example, given
`scaling = load_scaling(load_runs())`, change each phase to 1% of base tokens.

```python
from dataclasses import replace
from pathlib import Path

from experiments.belay_training_costs.inputs import load_context_pilots, load_runs, load_scaling
from experiments.belay_training_costs.stage_costs import ROOFLINE, WORKLOAD, Scenario, estimate

scaling = load_scaling(load_runs())
pilots = load_context_pilots(Path("pilots.json"), scaling)
phases = tuple(replace(phase, share=0.01) for phase in WORKLOAD.context_phases)
workload = replace(WORKLOAD, context_phases=phases)
scenario = Scenario("custom", workload, ROOFLINE, scaling.gpu, pilots)
recipe = scaling.recipe("s7n")
rung = next(r for r in recipe.rungs if r.run.name == "s7n-d1024")
result = estimate(rung.run, recipe.mfu, rung.base_flops, scenario)
```
