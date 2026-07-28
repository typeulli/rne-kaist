"""CMLP -- the dense-stack baseline with the process parameter taken away.

:mod:`models.mlp` on ``(t, z, y, x) -> T`` instead of ``(P, t, z, y, x) -> T``.
It is trained on the 175 W field only, with no validation split.
"""

from .agent import CMLPAgent, build_agent
from .model import ControlMLP

__all__ = ["ControlMLP", "CMLPAgent", "build_agent"]
