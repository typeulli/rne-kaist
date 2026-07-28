"""The plain regression baseline: (P, t, z, y, x) -> T, and nothing else.

Ported from ``typeulli-model-training/models/mlp``. Its ``model.py``, ``loss.py``,
``dataset.py`` and ``agent.py`` came across untouched: the physics in them is calibrated
in SI, and a unit slip inside a residual trains happily and is wrong. Only the harness
around them changed -- the split is a held-out power, the checkpoint is chosen on more
than RMSE, and the run writes into an archive entry rather than a global ``runs/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from share import harness, temporal

from .agent import MLPAgent
from .dataset import MLPDataset
from .loss import ScaledMSELoss
from .model import SimpleMLP

NAME = "mlp"
AMBIENT = 298.0


def add_args(ap) -> None:
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                    help="hidden layer widths")


def main(argv: list[str] | None = None) -> None:
    s = harness.prepare(NAME, __doc__, add_args, argv)
    a = s.args

    sampler = MLPDataset(s.train, s.generator)
    input_mean, input_scale = sampler.normalisation()
    architecture = dict(
        hidden_layers=tuple(a.hidden),
        input_mean=input_mean,
        input_scale=input_scale,
        temperature_offset=AMBIENT,
        temperature_scale=s.rise,
        time_silu_beta=temporal.silu_beta(a),
    )
    model = s.to(SimpleMLP(**architecture))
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
                time=inputs[:, 1:2],
                max_time=max_time,
                end_ratio=time_weight_end,
            )
        )
        return loss, {"data": loss.detach()}

    harness.go(NAME, s, model, architecture, MLPAgent, step)


if __name__ == "__main__":
    main()
