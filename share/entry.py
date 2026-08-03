"""Where a run writes, and nothing about how it trains.

Upstream every model scatters its output across three trees -- ``runs/<name>/`` for
the events, ``checkpoints/<model>/<name>.pt`` for the weights, ``figures/`` for the
plots -- and nothing ties the three together afterwards except a timestamp in the
filename. This repository keeps them in one archive entry instead, so a run is a
directory you can read start to finish: what it was, what it did, and the code and
data it did it with.

That is the whole of the difference. :func:`open` hands back the same
``(writer, best)`` pair a model's ``train.py`` used to build for itself, pointed at
the entry rather than at three separate trees, and :func:`close` renders the
figures and seals it. The training loop in between is untouched -- it is
``typeulli-model-training``'s, line for line, which is the point: anything that
moves a number belongs to that code, and anything that moves a *file* belongs here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter

from share import archiving
from share.corpus import find_grid
from share.grid import Run, load_run
from share.registry import build_agent
from share.utils import BestCheckpoint

# The power the figures cut through. Every power is trained on now, so this is not a
# held-out one -- it is simply the middle of the sweep, and the one every earlier
# report in this repository plots.
FIGURE_POWER = 175.0


def add_args(parser: Any) -> None:
    """The archive-side arguments, replacing upstream's --logdir/--checkpoint/--run-name."""
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="a solver run under data/, holding one data_<P>W.npy per power",
    )
    parser.add_argument("--tag", type=str, default=None, help="suffix on the archive entry")
    parser.add_argument(
        "--figure-power",
        type=float,
        default=FIGURE_POWER,
        help=f"the power the figures are drawn at (default: {FIGURE_POWER:g} W)",
    )
    parser.add_argument(
        "--figure-times",
        type=float,
        nargs="+",
        default=[0.5, 1.5, 2.5],
        help="snapshots the scan-line figure cuts at; snapped to the nearest stored step",
    )
    parser.add_argument("--lock", action="store_true", help="make the finished entry read-only")


def load(args: Any) -> Run:
    """The solver run named by ``--run``.

    Called before the corpus is read, because the corpus is read *out of* it: upstream
    globs a fixed ``DEFAULT_DATA_DIR``, and here the directory is an argument.
    """
    return load_run(args.run)


def open(model_name: str, run: Run, args: Any) -> tuple[archiving.Entry, SummaryWriter, BestCheckpoint]:
    """Open the entry this training run writes into.

    Returns the same ``(writer, best)`` pair a model's ``train.py`` would otherwise
    have constructed for itself, so the loop that follows is unchanged.
    """
    entry = archiving.open_entry(model_name, run, args.tag)
    writer = SummaryWriter(log_dir=str(entry.tensorboard))
    best = BestCheckpoint(entry.checkpoint, mode="min")

    # The events file exists once the writer has been constructed, so TensorBoard can
    # be given its `runs/` name now rather than after the first scalar.
    archiving.live_link(entry)

    print(f"[archive] {entry.dir.name}")
    print(f"[archive] tensorboard -> runs/{entry.dir.name}")
    return entry, writer, best


def close(
    model_name: str,
    entry: archiving.Entry,
    run: Run,
    args: Any,
    architecture: dict,
    best: BestCheckpoint,
    extra: dict | None = None,
    device: torch.device | str = "cpu",
) -> None:
    """Render the figures from the saved checkpoint and seal the entry."""
    figure_power = float(args.figure_power)
    try:
        _scanline(model_name, entry, run, args, figure_power, device)
    except Exception as error:  # a failed plot must not cost the run its archive
        print(f"[figures] scan line failed: {type(error).__name__}: {error}")

    archiving.finalise(
        entry,
        run,
        config={**vars(args), "architecture": architecture},
        metrics={
            "best": best.best,
            "best_step": best.step,
            "figure_power": figure_power,
            **(extra or {}),
        },
        lock=args.lock,
    )


def _scanline(
    model_name: str,
    entry: archiving.Entry,
    run: Run,
    args: Any,
    power: float,
    device: torch.device | str,
) -> None:
    """The scan-line figure, drawn by ``share/scanline.py`` -- upstream's, unchanged."""
    from share import scanline
    from share.corpus import MM

    grid = find_grid(run.dir, power)
    agent = build_agent(model_name, entry.checkpoint, device=device)

    # --exclude contracts the domain along with the data, so everything before the
    # first kept step is outside the range the network was normalised over. The
    # figure marks it rather than letting an extrapolation set the error scale.
    excluded = int(getattr(args, "exclude", 0) or 0)
    trained_from = float(run.t[excluded]) if excluded else None

    figure = scanline.draw(
        grid,
        agent,
        model_name,
        list(args.figure_times),
        5.0 * MM,  # the scan line runs down the middle of the plate
        None,  # top surface, where the laser deposits and the peak lives
        trained_from=trained_from,
        # config.json is not written until finalise, so the header is built from the
        # arguments directly. Same keys, same line.
        config=vars(args),
    )
    out = entry.figures / "scanline.png"
    figure.savefig(out, dpi=140)
    print(f"[figures] {out.relative_to(entry.dir.parent.parent)}")
