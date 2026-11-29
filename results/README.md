# Results

`study.json` stores the experiment settings, plans, executions, parameter screen and metrics. Use `src.evaluation.load()` to read it and `src.visualize` to inspect it. Execution rows retain the finite sampled trace and the scores from the integration substeps.

`ablation.json` records the paired safeguard screen. The other `ablation_*.json` files contain the extended budget and numerical stress checks. `timing.json` contains the five warmed repeats at the primary seed. `speed_ablation.json` compares warmed end-to-end solve times and trajectory agreement with each speed shortcut removed. `figures/` contains the report plots.

`correction_speed.json` compares each optimizer safeguard with its bypass in 11 paired warmed iLQR solves near upright. The speedup is the median of bypass time divided by enabled time. Ratios near 1 vary with timing noise. Backtracking is compared with full steps. The numerical ablations record changes in cost and convergence on harder cases.
