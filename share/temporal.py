"""Temporal ablations shared by every L-BFGS coordinate model.

The two experiments are intentionally mutually exclusive:

``weight-varied``
    Weight squared residuals linearly from early to late time. The requested
    end/start ratio defaults to 4 while the uniform-time mean stays one, so this
    changes which times matter without globally rescaling the objective.

``silu-varied``
    Warp only the normalised time coordinate with a time-conditioned SiLU,
    ``u * sigmoid(beta(t) * u)``. ``beta`` changes linearly over the run. This
    remains smooth, including for the PINN models that differentiate twice.
"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import Sequence

import torch
from torch import Tensor

EXPERIMENTS = ("weight-varied", "silu-varied")


def add_args(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--temporal-experiment",
        choices=EXPERIMENTS,
        default=None,
        help="L-BFGS-only temporal ablation; the two choices are mutually exclusive",
    )
    parser.add_argument(
        "--time-weight-end",
        type=float,
        default=4.0,
        help="late/early residual-weight ratio for weight-varied (default: 4)",
    )
    parser.add_argument(
        "--time-silu-beta-start",
        type=float,
        default=0.5,
        help="SiLU beta at t=0 for silu-varied (default: 0.5)",
    )
    parser.add_argument(
        "--time-silu-beta-end",
        type=float,
        default=2.0,
        help="SiLU beta at t=t_max for silu-varied (default: 2)",
    )


def validate(args: Namespace, parser: ArgumentParser) -> None:
    if args.temporal_experiment is not None and args.optimizer != "lbfgs":
        parser.error("--temporal-experiment requires --optimizer lbfgs")
    if args.time_weight_end < 1.0:
        parser.error("--time-weight-end must be at least 1")
    if args.time_silu_beta_start <= 0.0 or args.time_silu_beta_end <= 0.0:
        parser.error("time-SiLU beta values must be positive")


def archive_model(name: str, args: Namespace) -> str:
    if args.temporal_experiment is None:
        return name
    return f"typeulli-{name}-lbfgs-{args.temporal_experiment}"


def weight_end(args: Namespace) -> float | None:
    return args.time_weight_end if args.temporal_experiment == "weight-varied" else None


def silu_beta(args: Namespace) -> tuple[float, float] | None:
    if args.temporal_experiment != "silu-varied":
        return None
    return args.time_silu_beta_start, args.time_silu_beta_end


def time_fraction(time: Tensor, max_time: float) -> Tensor:
    if max_time <= 0.0:
        raise ValueError("max_time must be positive")
    return (time / max_time).clamp(0.0, 1.0)


def linear_weights(time: Tensor, max_time: float, end_ratio: float) -> Tensor:
    """Return weights increasing linearly in time with uniform-time mean one."""
    if end_ratio < 1.0:
        raise ValueError("end_ratio must be at least 1")
    raw = 1.0 + (end_ratio - 1.0) * time_fraction(time, max_time)
    return raw * (2.0 / (1.0 + end_ratio))


def mean_squared(
    residual: Tensor,
    scale: float = 1.0,
    *,
    time: Tensor | None = None,
    max_time: float | None = None,
    end_ratio: float | None = None,
) -> Tensor:
    squared = (residual / scale).pow(2)
    if end_ratio is None:
        return squared.mean()
    if time is None or max_time is None:
        raise ValueError("time and max_time are required for temporal weighting")
    return (squared * linear_weights(time, max_time, end_ratio)).mean()


def varied_silu_time(
    normalised: Tensor,
    time_index: int,
    beta_range: Sequence[float] | None,
) -> Tensor:
    """Apply time-conditioned SiLU to one normalised input column.

    Coordinate normalisation maps the run to ``u in [-1, 1]``. Its corresponding
    time fraction is therefore ``(u + 1) / 2``. The returned tensor is a clone so
    callers can safely reuse the original normalised coordinates.
    """
    if beta_range is None:
        return normalised
    if len(beta_range) != 2:
        raise ValueError("beta_range must contain (start, end)")
    start, end = float(beta_range[0]), float(beta_range[1])
    if start <= 0.0 or end <= 0.0:
        raise ValueError("SiLU beta values must be positive")

    u = normalised[:, time_index : time_index + 1]
    fraction = ((u + 1.0) * 0.5).clamp(0.0, 1.0)
    beta = start + (end - start) * fraction
    varied = normalised.clone()
    varied[:, time_index : time_index + 1] = u * torch.sigmoid(beta * u)
    return varied
