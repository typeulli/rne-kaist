"""The control for pimlp: physics-informed, and blind to the laser power.

The control is fitted only to the 175 W field, and its physics residuals use that same
power. There is no held-out validation split: the final optimisation step is checkpointed
and plotted against the 175 W training field.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from share import harness, temporal

from .agent import CPiMLPAgent
from .dataset import CPiMLPDataset, normalisation
from .loss import (
    PROPERTIES,
    LossWeights,
    PINNLoss,
    ResidualScales,
    peak_laser_flux,
)
from .model import ControlPhysicsMLP

NAME = "cpimlp"
AMBIENT = 298.0
TRAINING_POWER = 175.0


def add_args(ap) -> None:
    ap.add_argument("--batch-data", type=int, default=4096)
    ap.add_argument("--batch-physics", type=int, default=2048)
    ap.add_argument("--batch-boundary", type=int, default=1024)
    ap.add_argument("--w-data", type=float, default=1.0)
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--w-bc", type=float, default=1.0)
    ap.add_argument("--w-ic", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                    help="hidden layer widths")
    ap.add_argument("--gaussian-exponent-scale", type=float, default=1.0)
    ap.add_argument("--physics-power", type=float, default=None,
                    help="the power the physics terms are evaluated at; this model is not "
                         "allowed to be told one, so the residuals need it from outside")


def main(argv: list[str] | None = None) -> None:
    s = harness.prepare(NAME, __doc__, add_args, argv, train_power=TRAINING_POWER)
    a = s.args
    domain, max_power = s.corpus.domain, s.train.max_power

    # Data and physics describe the same single-power problem.
    if a.physics_power is None:
        a.physics_power = TRAINING_POWER

    sampler = CPiMLPDataset(
        s.train, s.generator,
        physics_power=a.physics_power,
        domain=domain,
        gaussian_exponent_scale=a.gaussian_exponent_scale,
    )
    input_mean, input_scale = normalisation(domain)  # no P column to normalise: that is the point
    architecture = dict(
        hidden_layers=tuple(a.hidden),
        input_mean=input_mean,
        input_scale=input_scale,
        temperature_offset=PROPERTIES.ambient_temperature,
        temperature_scale=s.rise,
        gaussian_exponent_scale=a.gaussian_exponent_scale,
        physics_power=a.physics_power,
        time_silu_beta=temporal.silu_beta(a),
    )
    model = s.to(ControlPhysicsMLP(**architecture))

    scales = ResidualScales.characteristic(
        properties=PROPERTIES,
        temperature_rise=s.rise,
        time_scale=float(domain.upper[3]),
        peak_flux=float(peak_laser_flux(max_power)),
    )
    weights = LossWeights(data=a.w_data, pde=a.w_pde, bc=a.w_bc, ic=a.w_ic)
    criterion = PINNLoss(
        PROPERTIES,
        weights=weights,
        scales=scales,
        time_weight_end=temporal.weight_end(a),
        max_time=float(domain.upper[3]),
    )

    def step():
        total, components = criterion(
            model, **sampler.batches(a.batch_data, a.batch_physics, a.batch_boundary)
        )
        return total, {k: v.detach() for k, v in components.items()}

    harness.go(NAME, s, model, architecture, CPiMLPAgent, step,
               extra={"scales": repr(scales), "weights": repr(weights)})


if __name__ == "__main__":
    main()
