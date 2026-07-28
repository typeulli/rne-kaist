"""The control for gmlp: gated, and blind to the laser power.

The control is fitted only to the 175 W field. There is no held-out validation split:
the final optimisation step is checkpointed and plotted against that same 175 W field.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from share import harness, temporal

from .agent import CGMLPAgent
from .dataset import CGMLPDataset
from .loss import ScaledMSELoss
from .model import ControlGatedMLP

NAME = "cgmlp"
AMBIENT = 298.0
TRAINING_POWER = 175.0


def add_args(ap) -> None:
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                    help="hidden layer widths")
    ap.add_argument("--gaussian-exponent-scale", type=float, default=1.0)
    ap.add_argument("--gate-offset", type=float, default=0.5)


def main(argv: list[str] | None = None) -> None:
    s = harness.prepare(NAME, __doc__, add_args, argv, train_power=TRAINING_POWER)
    a = s.args

    sampler = CGMLPDataset(s.train, s.generator)
    input_mean, input_scale = sampler.normalisation()
    architecture = dict(
        hidden_layers=tuple(a.hidden),
        input_mean=input_mean,
        input_scale=input_scale,
        temperature_offset=AMBIENT,
        temperature_scale=s.rise,
        gaussian_exponent_scale=a.gaussian_exponent_scale,
        gate_offset=a.gate_offset,
        time_silu_beta=temporal.silu_beta(a),
    )
    model = s.to(ControlGatedMLP(**architecture))
    criterion = ScaledMSELoss(scale=s.rise)
    time_weight_end = temporal.weight_end(a)
    max_time = float(s.corpus.domain.upper[3])

    def step():
        inputs, target = sampler.batch(a.batch_size)
        predicted = model(inputs)
        loss = (
            criterion(predicted, target)
            if time_weight_end is None
            else temporal.mean_squared(
                predicted - target,
                s.rise,
                time=inputs[:, 0:1],
                max_time=max_time,
                end_ratio=time_weight_end,
            )
        )
        return loss, {"data": loss.detach()}

    harness.go(NAME, s, model, architecture, CGMLPAgent, step)


if __name__ == "__main__":
    main()
