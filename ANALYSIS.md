# Pendubot evaluation protocol

The study compares iLQR and DDP through open-loop replay, replay followed by upright LQR, and trajectory feedback followed by upright LQR. LQR from the initial state serves as a baseline. Both switching modes use the same upright controller, so their paired comparison isolates the effect of swing-up feedback.

## Baseline and comparison

Use the specified model with 1 kg, 1 m uniform links. Check the two rest equilibria, unforced energy drift at finer RK4 resolutions and finite differences of the discrete derivatives. Verify matched-model replay before interpreting any perturbation.

Both planners use a 6 s horizon, a 0.02 s control interval, and the same objective and initial torque sequences. The baseline weights are `Q = diag(1, 1, 0.1, 0.1)`, `Q_N = diag(1000, 1000, 100, 100)` and `R = [[0.01]]`. The terminal weights prioritize arrival configuration and braking, and the objective penalizes torque without imposing a bound. Upright LQR runs for 5 s after handoff. The matched proposals are zero and `±8 sin(2π t / 2)` N·m. The 21-case comparison uses the zero proposal.

The planners use `eps_J = 1e-6` in objective units, `eps_u = 1e-3` N·m, a cap of 1200 outer iterations, the geometric step sizes `0.5**arange(16)`, and `mu = 1`. The evaluation records outer iterations, accepted updates, line-search rejections and invalid backward passes separately. It scores convergence separately from capture and hold. [Tassa et al.](https://doi.org/10.1109/ICRA.2014.6907001), [Liao and Shoemaker](https://doi.org/10.1109/9.86943), [Li and Todorov](https://doi.org/10.5220/0001143902220229)

Test both policies from nominal rest, from each independent initial joint offset (angles ±5°, speeds ±0.25 rad/s), and with one joint speed jump of ±0.5 rad/s at 1.5, 3 or 4.5 s. Run matched RK4 and four RK4 substeps per sample with the same sampled torque. Check representative cases at eight substeps. Compare with identical local hold gains and handoff timing. Control is sampled once per 0.02 s regardless of integration refinement. This separates sampled feedback from propagation error as in [Nešić and Teel](https://doi.org/10.1109/TAC.2004.831175).

Capture and hold require both absolute link tilts within 5° and both generalized speeds within 0.25 rad/s. Hold is scored at every integration point over five seconds, with a sensitivity check at 0.8 and 1.2 times the limits. Settling requires a 2° and 0.10 rad/s band until the end with at least 0.5 s observed. Kick recovery uses the same band relative to the nominal run and requires a continuous 0.25 s return. The evaluation also records tracking error, torque, mechanical energy and motor work. [Fantoni et al.](https://doi.org/10.1109/9.847110)

Both sine proposals use an amplitude of 8 N·m, between the model's 4.905 and 14.715 N·m gravity coefficients. A 2 s period gives three complete cycles and 100 samples per cycle. The opposite signs keep the sampled mean and input cost identical while starting the motion in different directions. Zero torque leaves the ideal Pendubot at downward rest. These three starts probe the dependence on initialization reported in Sec. IV-B of [Nganga and Wensing](https://arxiv.org/pdf/2103.03293#page=6).

## Parameter analysis

The five-setting screen uses nominal rest, the positive shoulder offset, and the negative mid-swing elbow kick. It compares a 100-iteration baseline with a 300-iteration budget and fourfold increases in the torque penalty, terminal speed weights, and both together. The comparison reports peak planned torque, cost under the baseline weights, and capture and hold counts. [Saltelli and Annoni](https://doi.org/10.1016/j.envsoft.2010.04.012)

Timing for the zero proposal uses five warmed solves per planner and reports the median and interquartile range. Each sine proposal has one warmed solve per planner.
