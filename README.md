# Pendubot swing-up and stabilization

Open `interface.ipynb` from the project root. It loads the saved study by default. Set the notebook's live option to generate a new study. `debugging.ipynb` is for checking individual controllers.

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab interface.ipynb
python -m unittest tests.model tests.controllers tests.evaluation
```

The default study uses 300 control intervals at 0.02 s, followed by a five-second upright hold. The [analysis plan](ANALYSIS.md) explains the scenarios, pass criteria, timing and parameter comparison.

- [src](src/README.md) contains the model, solver, policies and evaluation.
- [tests](tests/README.md) contains numerical checks and animation examples.
- [ui](ui/README.md) contains the animation template.
- [results](results/README.md) explains the saved study and figures.
- [theoretical analysis](theoretical_analysis/README.md) contains the derivations.
