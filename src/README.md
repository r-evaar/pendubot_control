# Source

`model.py` defines the pendubot dynamics. `solver.py` builds its RK4 map and compiled rollouts. `controllers_base.py` implements the derivation-based LQR, iLQR and DDP. `controllers.py` uses the numerical safeguards in `correction.py`.

`policy.py` executes a saved plan and applies local LQR after the swing-up. `evaluation.py` runs the comparisons and saves or loads a study. `metrics.py` scores the runs, `visualize.py` plots them, and `simulator.py` prepares the animation.
