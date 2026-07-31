"""Everything a model does around its own architecture, done once.

The nine coordinate models fall into exactly two shapes.

**data** -- ``loss(model(inputs), target)``. One batch of labelled points, a scaled MSE,
nothing else.

**pinn** -- ``loss(model, data=…, physics=…, boundary=…)``. Three batches, and the loss
comes back as a total plus a dict of components (pde, top, bottom, ic, …) because it is
the sum of residuals evaluated in different places.

That is the whole difference. Everything else -- reading the corpus, choosing a held-out
or single-power split, building the network from the data's own statistics, the optimiser,
the schedule, reporting, the checkpoint, the archive entry, and the figures -- was copied
nine times upstream and lives here once instead.

A model contributes three things and no more: ``build(domain, rise, max_power, args)``
returning ``(network, architecture)``, an ``add_args(parser)``, and the classes its
sampler and agent come from. Its ``train.py`` is the twenty lines that say so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))

from share import archiving, figures, metrics, plotting, temporal, tracking, training
from share.corpus import MM, SimulationDataset
from share.grid import load_run

AMBIENT = 298.0

# An Adam step is one gradient evaluation; an L-BFGS step is `--lbfgs-inner` of them plus
# whatever the line search costs. So the two are given the same *gradient* budget rather
# than the same iteration count, which would be comparing an apple to twenty oranges.
# The learning rate follows the same logic: a strong-Wolfe line search picks its own step
# length, and `lr` is only the initial guess it is allowed to shrink from.
DEFAULTS = {
    "adam": dict(iterations=20000, lr=1e-3, log_every=250),
    "lbfgs": dict(iterations=1000, lr=1.0, log_every=25),
}


def base_parser(name: str, doc: str) -> argparse.ArgumentParser:
    """The arguments every model takes, whatever it is inside."""
    ap = argparse.ArgumentParser(prog=f"train.py {name}", description=doc)
    ap.add_argument("--run", type=Path, required=True, help="a solver run under data/")
    ap.add_argument(
        "--holdout", type=float, default=175.0,
        help="the power kept out of training entirely, and scored on. Not a random "
             "sample of points from powers the model has already seen. Ignored by "
             "single-power control models.",
    )
    ap.add_argument(
        "--optimizer", choices=("adam", "lbfgs"), default="adam",
        help="lbfgs holds the batch still so its curvature estimate and its line search "
             "have one objective to work on; see share/training.optimiser_for",
    )
    ap.add_argument("--iterations", type=int, default=None,
                    help="default: 20000 (adam), 1000 (lbfgs) -- the same gradient budget")
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 1e-3 (adam), 1.0 (lbfgs)")
    ap.add_argument("--lbfgs-inner", type=int, default=20,
                    help="inner updates per step. Free to be > 1: the objective is fixed")
    ap.add_argument("--lbfgs-cycle", type=int, default=25,
                    help="steps a batch is held for. When it turns over the curvature "
                         "history is dropped with it. 0 holds one batch for the whole run")
    ap.add_argument("--log-every", type=int, default=None,
                    help="reporting cadence; default: 250 (adam), 25 (lbfgs)")
    ap.add_argument("--scalar-every", type=int, default=25)
    tracking.add_tracker_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--double", action="store_true", help="run in float64")
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--times", type=float, nargs="+", default=None,
                    help="snapshots to cut through in the figures; default: three spread over the run")
    exclusion = ap.add_mutually_exclusive_group()
    exclusion.add_argument(
        "--exclude-t0",
        action="store_true",
        help="exclude the t=0 snapshot from labelled training data and aggregate scores; "
             "PINN initial-condition losses remain enabled",
    )
    exclusion.add_argument(
        "--exclude-first-snapshots",
        type=int,
        default=0,
        metavar="N",
        help="exclude the first N snapshots from labelled training data and aggregate "
             "scores; PINN initial-condition losses remain enabled",
    )
    ap.add_argument(
        "--ambient-pad-y-to-index",
        type=int,
        default=None,
        metavar="INDEX",
        help="extend the labelled y grid through INDEX using ambient-temperature "
             "targets; the original grid starts at index 0",
    )
    ap.add_argument("--tag", type=str, default=None, help="suffix on the archive entry")
    ap.add_argument("--lock", action="store_true")
    temporal.add_args(ap)
    return ap


class Predictor:
    """The model's field on the grid, through its own agent -- the contract, live.

    Validation and final scoring need the whole volume at every snapshot, and every model
    already knows how to produce one: that is what ``agent.py`` is for. Wrapping the *live*
    network rather than a checkpoint means the agent sees each update as it happens, so the
    figures, the metrics and the saved weights can never drift apart.
    """

    def __init__(self, agent_cls, model, run, device):
        nt, nx, ny, nz = run.shape
        bounds = torch.tensor(
            [
                [0.0, float(run.x[-1]) * MM],
                [0.0, float(run.y[-1]) * MM],
                [0.0, float(run.z[-1]) * MM],
                [0.0, float(run.t[-1])],
            ]
        )
        self.agent = agent_cls(model, bounds, shape=(nz, ny, nx), device=device)
        self.query = [[float(t), 0.0] for t in run.t]

    def __call__(self, power: float) -> np.ndarray:
        """dT on the grid, ``(nt, nx, ny, nz)`` -- our axis order, not the contract's."""
        q = [[t, power] for t, _ in self.query]
        volume = self.agent.predict_of(q)[:, 0]  # [nt, D, H, W] = (nt, nz, ny, nx)
        return volume.permute(0, 3, 2, 1).cpu().numpy() - AMBIENT


class Setup:
    """What every model needs before it can build anything, gathered once."""

    def __init__(self, a, train_power: float | None = None):
        for key, value in DEFAULTS[a.optimizer].items():
            if getattr(a, key) is None:
                setattr(a, key, value)

        self.args = a
        self.device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float64 if a.double else torch.float32
        torch.manual_seed(a.seed)
        self.generator = torch.Generator(device=self.device).manual_seed(a.seed)

        self.run = load_run(a.run)
        excluded_snapshots = max(int(a.exclude_t0), a.exclude_first_snapshots)
        if excluded_snapshots < 0:
            raise ValueError(
                f"--exclude-first-snapshots must be non-negative, got "
                f"{a.exclude_first_snapshots}"
            )
        if excluded_snapshots >= len(self.run.t):
            raise ValueError(
                f"cannot exclude {excluded_snapshots} of {len(self.run.t)} snapshots"
            )
        a.excluded_snapshots = excluded_snapshots
        self.corpus = SimulationDataset.from_dir(
            self.run.dir, device=self.device, dtype=self.dtype
        )
        if a.ambient_pad_y_to_index is not None:
            before = len(self.corpus)
            original_y = torch.unique(self.corpus.coords[:, 1], sorted=True)
            self.corpus = self.corpus.with_ambient_y_padding(
                a.ambient_pad_y_to_index, AMBIENT
            )
            padded_y = torch.unique(self.corpus.coords[:, 1], sorted=True)
            a.ambient_pad_y_from_index = int(original_y.numel())
            a.ambient_pad_y_max_m = float(padded_y[-1])
            a.ambient_pad_temperature = AMBIENT
            print(
                f"[padding] added {len(self.corpus) - before:,} ambient-labelled rows "
                f"at y indices {original_y.numel()}..{padded_y.numel() - 1} "
                f"(y <= {float(padded_y[-1]) / MM:g} mm)"
            )
        self.validation = train_power is None
        if self.validation:
            self.train, self.held = self.corpus.split_by_power(a.holdout)
            if a.excluded_snapshots:
                before = len(self.train)
                self.train = self.train.excluding_initial_snapshots(a.excluded_snapshots)
                times = ", ".join(f"{float(t):g}" for t in self.run.t[:a.excluded_snapshots])
                print(
                    f"[temporal] excluded {before - len(self.train):,} labelled rows "
                    f"at t = {{{times}}}"
                )
            self.training_power = None
            self.rise = self.corpus.temperature_rise(AMBIENT)
            self.truth = self.run.dT(self.run.index_of(a.holdout))
            print(
                f"[data]  {self.run.dir.name}: {len(self.corpus):,} points, "
                f"{[int(p) for p in self.corpus.powers]} W\n"
                f"[split] {len(self.train):,} train, {len(self.held):,} held out at "
                f"{int(a.holdout)} W -- a whole power, never seen"
            )
        else:
            _, self.train = self.corpus.split_by_power(train_power)
            self.held = None
            self.training_power = float(train_power)
            if a.excluded_snapshots:
                before = len(self.train)
                self.train = self.train.excluding_initial_snapshots(a.excluded_snapshots)
                times = ", ".join(f"{float(t):g}" for t in self.run.t[:a.excluded_snapshots])
                print(
                    f"[temporal] excluded {before - len(self.train):,} labelled rows "
                    f"at t = {{{times}}}"
                )
            self.rise = self.train.temperature_rise(AMBIENT)
            self.truth = self.run.dT(self.run.index_of(train_power))
            a.training_power = self.training_power
            a.validation = False
            a.holdout = None
            print(
                f"[data]  {self.run.dir.name}: {len(self.corpus):,} points, "
                f"{[int(p) for p in self.corpus.powers]} W\n"
                f"[single power] {len(self.train):,} train rows at "
                f"{int(self.training_power)} W -- no validation split"
            )

    def to(self, model):
        return model.to(device=self.device, dtype=self.dtype)


def prepare(
    name: str,
    doc: str,
    add_args,
    argv,
    *,
    train_power: float | None = None,
) -> Setup:
    """Parse the arguments a model takes and load what it will be fitted to."""
    ap = base_parser(name, doc)
    add_args(ap)
    args = ap.parse_args(argv)
    temporal.validate(args, ap)
    return Setup(args, train_power=train_power)


def finish(
    name,
    a,
    run,
    model,
    architecture,
    predict,
    truth,
    entry,
    result,
    extra=None,
    *,
    training_power: float | None = None,
):
    """Score every power, render the figures, close the archive entry."""
    if training_power is not None:
        power = int(training_power)
        mine = predict(training_power)
        score = metrics.score(
            mine, truth, exclude_first_snapshots=a.excluded_snapshots
        )
        print(f"\ntraining power {power} W")
        print(
            f"RMSE={score['rmse']:.3f}K  Linf={score['linf']:.1f}K  "
            f"peak={score['peak']:+.2f}%"
        )

        want = a.times or [
            float(run.t[len(run.t) // 4]),
            float(run.t[len(run.t) // 2]),
            float(run.t[-1]),
        ]
        plotting.planes(truth, mine, run, power, entry.figures / "field.png", name)
        plotting.scanline(truth, mine, run, power, want, entry.figures / "scanline.png", name)
        figures.publish(entry.dir, model=name)

        archiving.finalise(
            entry,
            run,
            config={**vars(a), "architecture": architecture, **(extra or {})},
            metrics={
                "wall_s": round(result.wall_s, 1),
                "train_loss": result.best,
                "checkpoint_step": result.best_step,
                "training_power": power,
                "train_power_score": score,
            },
            lock=a.lock,
        )
        return

    scores = {}
    for i, p in enumerate(run.powers):
        scores[int(p)] = metrics.score(
            predict(float(p)),
            run.dT(i),
            exclude_first_snapshots=a.excluded_snapshots,
        )

    print(f"\n{'P':>6} {'RMSE':>9} {'Linf':>8} {'peak':>9}")
    print("-" * 36)
    for p, s in scores.items():
        held = "HELD OUT" if abs(p - a.holdout) < 1e-9 else ""
        print(f"{p:>5}W {s['rmse']:>8.3f}K {s['linf']:>7.1f}K {s['peak']:>8.2f}%   {held}")

    power = int(a.holdout)
    mine = predict(a.holdout)
    want = a.times or [float(run.t[len(run.t) // 4]), float(run.t[len(run.t) // 2]), float(run.t[-1])]
    plotting.planes(truth, mine, run, power, entry.figures / "field.png", name)
    plotting.scanline(truth, mine, run, power, want, entry.figures / "scanline.png", name)
    figures.publish(entry.dir, model=name)

    archiving.finalise(
        entry, run,
        config={**vars(a), "architecture": architecture, **(extra or {})},
        metrics={
            "wall_s": round(result.wall_s, 1),
            "select": result.best,
            "select_step": result.best_step,
            "holdout_power": power,
            "per_power": scores,
        },
        lock=a.lock,
    )


def go(name, s: Setup, model, architecture, agent_cls, step, extra=None) -> None:
    """Open the entry, run the loop, score every power, render, close.

    The last thing a model's ``train.py`` does, once it has built the three things only it
    knows how to build: the network, its optimisation step, and the agent that turns it
    back into a temperature field.
    """
    a, run = s.args, s.run
    predict = Predictor(agent_cls, model, run, s.device)
    archive_name = temporal.archive_model(name, a)
    entry = archiving.open_entry(archive_name, run, a.tag, source_model=name)
    payload = {
        "architecture": architecture,
        "bounds": predict.agent.bounds.cpu(),
        "shape": predict.agent.shape,
    }
    if s.validation:
        payload["holdout"] = a.holdout
    else:
        payload["training_power"] = s.training_power
    result = training.run(
        entry,
        model,
        step,
        (lambda: predict(a.holdout)) if s.validation else None,
        s.truth if s.validation else None,
        a,
        payload,
        s.generator,
    )
    finish(
        name,
        a,
        run,
        model,
        architecture,
        predict,
        s.truth,
        entry,
        result,
        extra,
        training_power=s.training_power,
    )
