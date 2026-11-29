# Pendubot evaluation plan

The assignment controls the required comparison. The earlier evaluation plan supplies the proposed test grid and thresholds. The draft IEEE report is an example of a smaller study, and its numbers are kept separate from results generated with this checkout.

| Gap in the draft | What to measure in this study |
|---|---|
| Four execution cases and a ten-second hold scored only at control ticks | A fixed switch at 6 s and five seconds of hold. Use the 21 paired scenarios below. Check every fine integration point during hold. |
| Only open-loop and feedback executions of selected plans | Include controller-only replay and LQR from the start. Compare open loop followed by LQR with trajectory feedback followed by the same LQR to isolate the effect of swing-up feedback. |
| A single short iteration diagnostic | Plot complete accepted-cost histories and report 10, 100, 300 and 1200 iteration budgets. Count outer iterations, accepted updates, line-search rejections and invalid backward passes separately. A solver stop and a physical success are separate outcomes. |
| Mixed setup and execution sensitivity | Save the exact initial torque sequences, model, initial states, weights, time steps, line search and stop settings. Reuse each paired plan and gain sequence across its disturbances. Check warm runtime separately from compilation. |
| A single tolerance and aggregate errors | Score physical link tilts and joint speeds at capture and throughout hold. Report signed joint errors, first breach, settling, overshoot, tracking error, work and torque demand. Recheck pass counts at 0.8 and 1.2 times the threshold. |
| Few explanations for failed motion | Plot energy, motor work and effort. Compare a failed open-loop case with its feedback counterpart. Use finite trajectory prefixes to report divergence. Keep all failed plans in the saved results. |

## Baseline and comparison

Use the specified model with 1 kg, 1 m uniform links. Check the two rest equilibria, unforced energy drift at finer RK4 resolutions and finite differences of the discrete derivatives. Verify matched-model replay before interpreting any perturbation.

Use a 6 s horizon, 0.02 s control interval, and 5 s hold. The baseline is `Q = diag(1, 1, 0.1, 0.1)`, `Q_N = diag(1000, 1000, 100, 100)` and `R = [[0.01]]`. This is the qualified configuration from the working project. Its terminal weights prioritize arrival configuration and braking over transient state error. The torque weight is a penalty and does not bound torque. Use identical weights, horizon, tolerance and starts for both methods. The matched proposals are zero and `±8 sin(2π t / 2)` N·m. Use the zero plan for the primary comparison and report alternate starts separately.

The shared convergence settings are `eps_J = 1e-6` in objective units, `eps_u = 1e-3` N·m, and a limit of 1200 outer iterations. The limit allows the tested problem to approach stationarity and is not a predicted convergence count. Regard a physical pass at a lower budget as evidence of capture and hold, not as an optimizer convergence claim. Use the geometric alpha grid `0.5**arange(16)` and `mu = 1` as the baseline and probe both independently. DDP's curvature, regularization and local line search are motivated by [Tassa et al.](https://doi.org/10.1109/ICRA.2014.6907001), [Liao and Shoemaker](https://doi.org/10.1109/9.86943) and [Li and Todorov](https://doi.org/10.5220/0001143902220229), not by a universal preferred cap or weight setting.

Test both policies from nominal rest, from each independent initial joint offset (angles ±5°, speeds ±0.25 rad/s), and with one joint speed jump of ±0.5 rad/s at 1.5, 3 or 4.5 s. Run matched RK4 and four RK4 substeps per sample with the same sampled torque. Check representative cases at eight substeps. Compare with identical local hold gains and handoff timing. Control is sampled once per 0.02 s regardless of integration refinement. This separates sampled feedback from propagation error as in [Nešić and Teel](https://doi.org/10.1109/TAC.2004.831175).

Capture and hold require both absolute link tilts within 5° and both generalized speeds within 0.25 rad/s. Score hold over the entire five seconds. Settling requires a 2° and 0.10 rad/s band until the end with at least 0.5 s observed. For a kick, use the same band relative to the corresponding nominal run and require a continuous 0.25 s return. Keep perturbation injection, energy changes and actual sampled control distinct. The energy interpretation follows [Fantoni et al.](https://doi.org/10.1109/9.847110). A sampled linear stability check and nonlinear hold data are local evidence, not an attraction-region certificate. [Tedrake et al.](https://doi.org/10.1177/0278364910369189)

## Parameter analysis

Use a short screening budget on nominal, positive shoulder offset, and negative mid-swing elbow kick. Perturb running state, torque and terminal weight blocks independently around the baseline. Measure shorter and longer horizons at the same 0.02 s control interval. Test low and high endpoints of the horizon–torque and terminal speed–torque combinations. Rescore changed weights with the baseline objective, label the horizon, and keep physical pass rates separate. Compare timing at the same device, precision and configuration. [Saltelli and Annoni](https://doi.org/10.1016/j.envsoft.2010.04.012) · [Dolan and Moré](https://doi.org/10.1007/s101070100263)

Keep the baseline frozen for the 21-case comparison. Treat the parameter sweep as a finite-budget screen, not a global tuning study. Retain the paired counts, exact thresholds, initial proposals and optimizer settings for every reported result. Defer the optional randomized robustness estimate, simulated motor limits and plant-mismatch sweeps until the required comparison is complete.

For a paired fine-grid kick where tracking and open loop differ, replay both policies at magnitudes 0.125, 0.25, 0.5, 1 and 2 rad/s in the same direction and phase. Judge each tested magnitude independently. Use five warmed repeats on the primary seed and one warm solve per alternate seed. Report medians and IQR only where repeated measurements exist.
