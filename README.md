# Pendubot swing-up and stabilization

Open `interface.ipynb` from the project root. It loads the study results by default. Set `use_corrections=False` in `controller_params` to run the derivation-based controllers. With `use_corrections=True`, set `use_optimized = True` to rerun the study. `debugging.ipynb` runs individual controller checks.

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab interface.ipynb
python -m unittest tests.model tests.controllers tests.evaluation
```

The default study uses 300 control intervals at 0.02 s, followed by a five-second upright hold. See the [evaluation protocol](ANALYSIS.md) for the scenarios, pass criteria, timing and parameter comparison.

- [src](src/README.md) contains the model, solver, policies and evaluation.
- [tests](tests/README.md) contains numerical checks and animation examples.
- [ui](ui/README.md) contains the animation template.
- [results](results/README.md) explains the saved study and figures.
- [theoretical analysis](theoretical_analysis/README.md) contains the derivations.
