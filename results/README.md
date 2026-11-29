# Results

`study.json` stores the experiment settings, plans, executions, parameter screen and metrics. Use `src.evaluation.load()` to read it and `src.visualize` to inspect it. Execution rows retain the finite sampled trace and the scores from the integration substeps.

`ablation.json` records the paired safeguard screen. The other `ablation_*.json` files contain the extended budget and numerical stress checks. `timing.json` contains the five warmed repeats at the primary seed. `figures/` contains the report plots.
