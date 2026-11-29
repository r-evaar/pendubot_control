# Source

`model.py` defines the pendubot dynamics. `solver.py` builds its RK4 map and compiled rollouts. `controllers.py` implements LQR, iLQR and DDP. `correction.py` contains numerical safeguards and controller example validation.

`policy.py` executes a saved plan and applies local LQR after the swing-up. `evaluation.py` runs the comparisons and saves or loads a study. `metrics.py` scores the runs, `visualize.py` plots them, and `simulator.py` prepares the animation.
