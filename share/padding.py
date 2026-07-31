"""Ambient labels past the edge of the solver's y grid, and where they must not reach.

The solver stops at y = 10 mm. The plate does not -- it is simply cold out there --
but the corpus has no row that says so, and a network is least constrained exactly
where its data runs out. :meth:`SimulationDataset.with_ambient_y_padding` adds the
missing rows: ambient, out to whatever index is asked for.

**The whole subtlety is that this is a statement about labels, not about physics.**
Two different things are read off the corpus, and the padding belongs to only one:

``domain`` (after padding)
    What the network is normalised over. The padded rows are points it is asked to
    answer at, so they have to fall inside the range its inputs are scaled by;
    leaving them outside would ask it to extrapolate at the very points that exist
    to stop it extrapolating.

``physics_domain`` (before padding)
    Where the simulation was solved, and therefore the only place a PDE residual,
    a boundary condition, or a reconstruction grid means anything. Collocation
    points drawn past y = 10 mm enforce conduction in a region nobody modelled, and
    -- worse -- a lateral boundary condition placed on the padded face silently
    *removes* the one at the real edge, which is the condition that was doing the
    work.

An earlier version of this feature passed the padded domain to both, and the PINN
models spent a third of their physics budget outside the plate with their lateral
boundary condition 5 mm past where it belonged. Hence :func:`apply` returning the
corpus alone: the caller keeps ``physics_domain`` from before the call, and the two
can never be confused by a later edit.
"""

from __future__ import annotations

from typing import Any

from share.corpus import Domain, SimulationDataset


def add_args(parser: Any) -> None:
    """Register ``--pad-y-to-index``."""
    parser.add_argument(
        "--pad-y-to-index",
        type=int,
        default=None,
        metavar="INDEX",
        help="extend the labelled y grid through INDEX with ambient-temperature "
        "targets; the solver's own grid ends at index 40 (y = 10 mm), so e.g. 60 "
        "adds 5 mm of cold plate. Labels and normalisation only -- the physics "
        "terms and the reconstruction grid keep the solver's domain",
    )


def strip(split: SimulationDataset, physics_domain: Domain) -> SimulationDataset:
    """Drop padded rows from a validation split.

    The padding is applied before the split, so a tenth of it lands in the
    validation half -- and those rows are constant ambient, which any fit gets
    almost exactly right. Left in, they pull the reported RMSE down for a reason
    that has nothing to do with the model: a padded run scored 10.70 K against an
    unpadded 12.91 K on the same seed, and the entire gap was the padding marking
    its own homework.

    Validation answers "how well does this do on the field the solver produced",
    so it is scored on the solver's grid alone. Training keeps every padded row --
    that is what they are for.
    """
    keep = split.coords[:, 1] <= physics_domain.upper[1]
    if bool(keep.all()):
        return split
    dropped = int((~keep).sum())
    print(f"[padding] {dropped:,} padded rows dropped from validation; scored on the solver's grid")
    return split.subset(keep)


def apply(corpus: SimulationDataset, args: Any, ambient: float) -> SimulationDataset:
    """The corpus with ambient y padding, or unchanged when it was not asked for.

    Deliberately returns only the corpus. ``physics_domain`` is whatever the caller
    read *before* calling this, which is the point -- see the module docstring.
    """
    last_index = getattr(args, "pad_y_to_index", None)
    if last_index is None:
        return corpus

    before = len(corpus)
    padded = corpus.with_ambient_y_padding(last_index, ambient)
    if len(padded) == before:
        print(f"[padding] y already reaches index {last_index}; nothing added")
        return padded

    import torch

    y = torch.unique(padded.coords[:, 1], sorted=True)
    original = torch.unique(corpus.coords[:, 1], sorted=True).numel()
    print(
        f"[padding] {len(padded) - before:,} ambient rows at y indices "
        f"{original}..{y.numel() - 1} (out to y = {float(y[-1]) * 1e3:g} mm); "
        f"physics and bounds stay on the solver's grid"
    )
    return padded
