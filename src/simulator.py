from html import escape
import json
from pathlib import Path

import numpy as np
from IPython.display import IFrame

from .model import PendubotModel


def animate(model: PendubotModel, states, dt: float, torque=None) -> IFrame:
    """Animate states with optional sampled torque or a torque(t, x) callable."""
    states = np.asarray(states, dtype=float)
    if callable(torque):
        torque = [torque(i * dt, x) for i, x in enumerate(states)]
    if torque is not None:
        torque = np.asarray(torque, dtype=float)
        if torque.ndim == 2 and torque.shape[1] == 1:
            torque = torque[:, 0]
        if torque.shape == (len(states) - 1,) and torque.size:
            torque = np.append(torque, torque[-1]) # Final state shows the last applied torque.
        if torque.shape != (len(states),):
            raise ValueError("Expected one torque sample per state or state interval")

    data = json.dumps({
        "angles": states[:, :2].tolist(),
        "lengths": [float(model.l1), float(model.l2)],
        "dt": float(dt),
        "torques": None if torque is None else torque.tolist(),
    }, allow_nan=False)
    template = Path(__file__).resolve().parents[1] / "ui" / "ani_ui.html"
    page = template.read_text(encoding="utf-8").replace("__TRAJECTORY__", data)
    return IFrame(
        src="about:blank",
        width="100%",
        height=410,
        extras=[
            'title="Pendubot animation"',
            'sandbox="allow-scripts"',
            'style="display:block; width:100%; max-width:900px; height:clamp(385px,46vw,410px); '
            'margin-inline:auto; color-scheme:only light; border:0"',
            f'srcdoc="{escape(page, quote=True)}"',
        ],
    )
