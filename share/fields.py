"""Evaluate an agent on physical coordinates.

Lifted from ``typeulli-model-training/visualize.py`` so the figure scripts can
share it without importing a command-line tool.
"""

from __future__ import annotations

import numpy as np

from share.agent import BaseAgent


def predict(agent: BaseAgent, coords: np.ndarray, power: float) -> np.ndarray:
    """Evaluate the agent on ``[N, 4]`` physical ``(x, y, z, t)``, returning ``[N]`` Kelvin."""
    inputs = np.concatenate(
        [coords, np.full((coords.shape[0], 1), power, dtype=coords.dtype)], axis=1
    )
    return agent.predict_at(inputs).squeeze(-1).cpu().numpy()
