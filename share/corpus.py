"""Shared access to the simulation output produced by ``rne-am-simulation``.

Every model in ``models/`` reads the same ``.npy`` corpus through this module, so
the on-disk layout, the unit conversion and the train/validation split are
defined exactly once.

The corpus is split on disk by laser power, not by row:

``rne-am-simulation/data/train``
    the powers a model may fit -- 100, 125, 150, 175, 200, 225, 250 W.
``rne-am-simulation/data/valid``
    powers held out entirely, to measure generalisation *across ``P``* rather
    than across points of a power the model has already seen.

:data:`DEFAULT_DATA_DIR` points at ``train`` alone, so the held-out powers
cannot be swept up by the recursive glob and silently trained on.

Each file is a structured grid of ``(x, y, z, t, P, T)`` rows -- ``161 x 41 x
25 x 8 = 1320200`` for the shipped sweep. ``P`` is constant within a file, so a
branch network only has something to learn once several files at different
powers are present; all of them are globbed and concatenated automatically.

Two views of the same data are offered:

* :class:`SimulationDataset` -- the flat point cloud, held entirely in memory,
  for random-batch training. Coordinates are in SI units (metres, seconds,
  Kelvin); the raw files store millimetres and are converted on load.
* :func:`load_grid` -- one file reshaped back onto its structured axes, for the
  calibration fit and the plotting scripts.

Grid fields are stored as ``[nt, nz, ny, nx]``, i.e. ``field[n, k, j, i]`` is
``T(x[i], y[j], z[k], t[n])``. The trailing three axes are the ``(D, H, W)`` of
a PyTorch ``Conv3d`` tensor, which is the layout every agent's ``predict_of``
returns; the raw files are in the opposite ``(x, y, z, t)`` order and are
transposed once here rather than at every call site.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

MM = 1.0e-3

# One level up from share/, unlike upstream where this file sits at the root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# A solver run directory holds every power together as `data/<run>/data_*.npy`,
# rather than upstream's train/valid split across two sibling trees. Which power
# is held out is a training argument, so there is nothing to separate on disk.
DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_DATA_DIR = DATA_ROOT
DEFAULT_VALID_DIR = DATA_ROOT

# The resolution of the shipped simulation, as ``(D, H, W) = (nz, ny, nx)``.
# Agents default to reconstructing the field on exactly this grid.
DEFAULT_FIELD_SHAPE = (25, 41, 161)


def find_data_files(data_dir: Path = DEFAULT_DATA_DIR) -> list[Path]:
    """Every ``.npy`` under ``data_dir``, recursively, in a stable order."""
    paths = sorted(data_dir.rglob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"no .npy files under {data_dir}")
    return paths


def _check_raw(path: Path, raw: np.ndarray) -> None:
    if raw.ndim != 2 or raw.shape[1] != 6:
        raise ValueError(
            f"{path}: expected [N, 6] of (x, y, z, t, P, T), got {raw.shape}"
        )


# ---------------------------------------------------------------------------
# Structured view
# ---------------------------------------------------------------------------


@dataclass
class Grid:
    """A simulation file reshaped onto its structured ``(x, y, z, t)`` axes."""

    name: str
    x: np.ndarray  # [nx] in metres
    y: np.ndarray  # [ny] in metres
    z: np.ndarray  # [nz] in metres
    t: np.ndarray  # [nt] in seconds
    temperature: np.ndarray  # [nt, nz, ny, nx] in Kelvin
    power: float  # W

    @property
    def spacing(self) -> tuple[float, float, float, float]:
        """``(dx, dy, dz, dt)``, valid because every axis is uniformly sampled."""
        return (
            float(self.x[1] - self.x[0]),
            float(self.y[1] - self.y[0]),
            float(self.z[1] - self.z[0]),
            float(self.t[1] - self.t[0]),
        )

    @property
    def field_shape(self) -> tuple[int, int, int]:
        """``(D, H, W) = (nz, ny, nx)``."""
        return (self.z.size, self.y.size, self.x.size)

    def exclude_initial_steps(self, count: int) -> "Grid":
        """This grid without its first ``count`` time steps.

        The ``t`` axis and the leading axis of ``temperature`` are cut together,
        so the result is still a complete structured grid -- one that simply
        starts later.
        """
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count == 0:
            return self
        if count >= self.t.size:
            raise ValueError(
                f"cannot exclude {count} of the {self.t.size} time steps in {self.name}"
            )
        return Grid(
            name=self.name,
            x=self.x,
            y=self.y,
            z=self.z,
            t=self.t[count:],
            temperature=self.temperature[count:],
            power=self.power,
        )


def load_grid(path: Path) -> Grid:
    """Reshape an ``[N, 6]`` file of ``(x, y, z, t, P, T)`` rows onto its grid."""
    raw = np.load(path).astype(np.float64)
    _check_raw(path, raw)

    axes = [np.unique(raw[:, i]) for i in range(4)]
    index = tuple(np.searchsorted(axis, raw[:, i]) for i, axis in enumerate(axes))
    field = np.full([len(axis) for axis in axes], np.nan)
    field[index] = raw[:, 5]
    if np.isnan(field).any():
        raise ValueError(f"{path}: rows do not fill a complete structured grid")

    powers = np.unique(raw[:, 4])
    if powers.size != 1:
        raise ValueError(f"{path}: expected a single laser power, got {powers.tolist()}")

    x, y, z, t = axes
    return Grid(
        name=path.name,
        x=x * MM,
        y=y * MM,
        z=z * MM,
        t=t,
        temperature=np.transpose(field, (3, 2, 1, 0)),  # (x,y,z,t) -> (t,z,y,x)
        power=float(powers[0]),
    )


def file_power(path: Path) -> float:
    """The laser power of a file, read from its first row without loading it.

    ``P`` is constant within a file, so one row settles it -- and probing a
    multi-gigabyte file just to read a single scalar column would otherwise
    load the whole thing.
    """
    return float(np.load(path, mmap_mode="r")[0, 4])


def find_grid(
    data_dir: Path = DEFAULT_DATA_DIR, power: float = 0.0, tolerance: float = 1e-9
) -> Grid:
    """Load the simulation file whose laser power matches ``power``."""
    available = []
    for path in find_data_files(data_dir):
        candidate = file_power(path)
        if abs(candidate - power) < tolerance:
            return load_grid(path)
        available.append(candidate)
    raise ValueError(f"no file at P = {power} W; available: {sorted(available)}")


# ---------------------------------------------------------------------------
# Flat view
# ---------------------------------------------------------------------------


@dataclass
class Domain:
    """Axis-aligned space-time bounds, ``[4, 2]`` as ``(lower, upper)`` per axis."""

    bounds: Tensor

    @property
    def lower(self) -> Tensor:
        return self.bounds[:, 0]

    @property
    def upper(self) -> Tensor:
        return self.bounds[:, 1]

    @property
    def center(self) -> Tensor:
        return 0.5 * (self.lower + self.upper)

    @property
    def half_width(self) -> Tensor:
        return 0.5 * (self.upper - self.lower)

    def uniform(self, count: int, generator: torch.Generator) -> Tensor:
        """``[count, 4]`` points drawn uniformly from the box."""
        unit = torch.rand(
            (count, self.bounds.size(0)),
            generator=generator,
            device=self.bounds.device,
            dtype=self.bounds.dtype,
        )
        return self.lower + unit * (self.upper - self.lower)

    def face(
        self, axis: int, upper: bool, count: int, generator: torch.Generator
    ) -> Tensor:
        """Uniform points on one axis-aligned face, with that axis pinned to a bound."""
        coords = self.uniform(count, generator)
        coords[:, axis] = self.upper[axis] if upper else self.lower[axis]
        return coords


class SimulationDataset(Dataset):
    """The whole corpus as a flat point cloud of ``(x, y, z, t) -> T`` at a given ``P``.

    Held entirely in memory (and on the training device) because every loss term
    draws random batches from it; there is no sequential epoch to stream.
    """

    def __init__(self, coords: Tensor, power: Tensor, temperature: Tensor) -> None:
        if coords.size(0) != power.size(0) or coords.size(0) != temperature.size(0):
            raise ValueError("coords, power and temperature must agree in length")
        if coords.dim() != 2 or coords.size(1) != 4:
            raise ValueError(f"coords must be [N, 4], got {tuple(coords.shape)}")

        self.coords = coords
        self.power = power
        self.temperature = temperature

    # -- construction --------------------------------------------------------

    @classmethod
    def from_files(
        cls,
        paths: list[Path],
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        clip_below: float | None = None,
        exclude_steps: int = 0,
        verbose: bool = True,
    ) -> "SimulationDataset":
        """Load and concatenate ``paths``.

        ``clip_below`` raises every temperature to that floor. Sub-ambient rows
        (~5% of the corpus) are a solver artefact -- with heating only, ``T`` can
        never fall below ``T_amb`` -- but they are left untouched unless asked
        for, rather than silently editing the source data.

        ``exclude_steps`` drops the first that many time steps; see
        :meth:`exclude_initial_steps`. It is applied here, before the split, so
        the excluded steps are absent from the validation half as well and the
        domain the models derive from the corpus contracts with them.
        """
        if not paths:
            raise FileNotFoundError("no .npy files given")

        coord_blocks, power_blocks, temperature_blocks = [], [], []
        for path in paths:
            raw = np.load(path).astype(np.float64)
            _check_raw(path, raw)

            coords = raw[:, :4].copy()
            coords[:, :3] *= MM
            power = raw[:, 4:5].copy()
            temperature = raw[:, 5:6].copy()

            if clip_below is not None:
                below = temperature < clip_below
                if below.any():
                    if verbose:
                        print(
                            f"[data] {path.name}: {below.sum()} of {below.size} rows "
                            f"below {clip_below} K (min {temperature.min():.2f} K) -- clipped"
                        )
                    temperature = np.maximum(temperature, clip_below)

            if verbose:
                print(
                    f"[data] {path.name}: {raw.shape[0]} rows, "
                    f"P={np.unique(power).tolist()} W"
                )
            coord_blocks.append(coords)
            power_blocks.append(power)
            temperature_blocks.append(temperature)

        def stack(blocks: list[np.ndarray]) -> Tensor:
            return torch.as_tensor(np.concatenate(blocks), dtype=dtype, device=device)

        dataset = cls(stack(coord_blocks), stack(power_blocks), stack(temperature_blocks))
        return dataset.exclude_initial_steps(exclude_steps, verbose=verbose)

    @classmethod
    def from_dir(
        cls, data_dir: Path = DEFAULT_DATA_DIR, **kwargs
    ) -> "SimulationDataset":
        """Load every ``.npy`` under ``data_dir``, recursively."""
        return cls.from_files(find_data_files(data_dir), **kwargs)

    # -- Dataset protocol ----------------------------------------------------

    def __len__(self) -> int:
        return self.coords.size(0)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.coords[index], self.power[index], self.temperature[index]

    # -- statistics ----------------------------------------------------------

    @property
    def domain(self) -> Domain:
        """The bounding box of the sampled ``(x, y, z, t)``."""
        return Domain(
            bounds=torch.stack(
                (self.coords.min(dim=0).values, self.coords.max(dim=0).values), dim=1
            )
        )

    @property
    def powers(self) -> Tensor:
        """The distinct laser powers present, ascending."""
        return torch.unique(self.power)

    @property
    def times(self) -> Tensor:
        """The distinct sample times present, ascending -- the corpus's time steps."""
        return torch.unique(self.coords[:, 3])

    @property
    def max_power(self) -> float:
        return float(self.powers.max())

    def temperature_rise(self, reference: float) -> float:
        """``T_max - reference``, the characteristic scale of the output."""
        return float(self.temperature.max()) - reference

    # -- slicing -------------------------------------------------------------

    def subset(self, index: Tensor) -> "SimulationDataset":
        return SimulationDataset(
            self.coords[index], self.power[index], self.temperature[index]
        )

    def exclude_initial_steps(
        self, count: int, verbose: bool = False
    ) -> "SimulationDataset":
        """Every row except those of the first ``count`` time steps.

        A time step is one distinct value of ``t``, not one row: the corpus is a
        structured grid flattened, so a step carries ``nz * ny * nx`` rows at each
        power and they are dropped together. The rows are all that is removed, so
        :attr:`domain` -- which is read off the rows that remain -- starts at the
        earliest step kept rather than at ``t = 0``.
        """
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count == 0:
            return self

        times = self.times
        if count >= times.numel():
            raise ValueError(
                f"cannot exclude {count} of the {times.numel()} time steps present"
            )

        # `cutoff` is one of the sampled times rather than a computed one, so the
        # comparison is exact and needs no tolerance.
        cutoff = times[count]
        keep = self.coords[:, 3] >= cutoff
        if verbose:
            print(
                f"[data] excluding the first {count} of {times.numel()} time steps "
                f"(t < {float(cutoff):g} s): {int((~keep).sum())} rows dropped, "
                f"{int(keep.sum())} kept"
            )
        return self.subset(keep)

    def at_time(self, time: float | Tensor) -> "SimulationDataset":
        """The rows sampled at exactly ``time``.

        Compared exactly, which is safe because the caller takes ``time`` from
        the data -- typically ``domain.lower[3]``, the earliest step present --
        rather than computing it.
        """
        selected = self.subset(self.coords[:, 3] == time)
        if len(selected) == 0:
            raise ValueError(f"no rows at t = {float(time)} s")
        return selected

    def with_ambient_y_padding(
        self, last_index: int, ambient: float
    ) -> "SimulationDataset":
        """Extend the y grid through ``last_index`` with ambient-labelled layers.

        The solver stops at y = 10 mm, but the plate does not: the field is simply
        cold out there, and nothing in the corpus says so. A network fitted to the
        corpus alone is free to do whatever it likes past the last sampled row, and
        what it does is bend -- the boundary is where an unconstrained fit has the
        least to lose. These rows say "ambient, all the way out", which costs the
        fit nothing where it already had data and pins it where it did not.

        Existing y coordinates are read as indices ``0 .. ny - 1``. New layers keep
        the measured spacing and duplicate every ``(x, z, t, P)`` present on the
        current upper-y face, replacing only y and the temperature.

        **These are labels, not domain.** The padded rows widen what the network is
        normalised over, because they are points it is asked about; they do not
        widen where the physics is solved. A PDE residual or a lateral boundary
        condition placed out here would be describing a region the solver never
        modelled -- see share/padding.py, which keeps the two apart.
        """
        if last_index < 0:
            raise ValueError(f"last y index must be non-negative, got {last_index}")

        y = torch.unique(self.coords[:, 1], sorted=True)
        if y.numel() < 2:
            raise ValueError("ambient y padding needs at least two existing y coordinates")
        current_last = y.numel() - 1
        if last_index < current_last:
            raise ValueError(
                f"cannot pad through y index {last_index}; data already reaches "
                f"index {current_last}"
            )
        count = last_index - current_last
        if count == 0:
            return self

        differences = y[1:] - y[:-1]
        step = differences[0]
        if not torch.allclose(
            differences, step.expand_as(differences), rtol=1e-5, atol=1e-9
        ):
            raise ValueError("ambient y padding requires a uniformly spaced y grid")

        edge = self.coords[:, 1] == y[-1]
        edge_count = int(edge.sum())
        if edge_count == 0:
            raise ValueError("could not find rows on the upper-y face")

        padded_coords = self.coords[edge].repeat((count, 1))
        padded_y = y[-1] + step * torch.arange(
            1, count + 1, device=self.coords.device, dtype=self.coords.dtype
        )
        padded_coords[:, 1] = padded_y.repeat_interleave(edge_count)
        padded_power = self.power[edge].repeat((count, 1))
        padded_temperature = torch.full(
            (count * edge_count, 1),
            ambient,
            device=self.temperature.device,
            dtype=self.temperature.dtype,
        )
        return SimulationDataset(
            torch.cat((self.coords, padded_coords)),
            torch.cat((self.power, padded_power)),
            torch.cat((self.temperature, padded_temperature)),
        )

    def split(
        self, val_fraction: float, generator: torch.Generator
    ) -> tuple["SimulationDataset", "SimulationDataset"]:
        """Random ``(train, validation)`` split by row."""
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")

        permutation = torch.randperm(
            len(self), generator=generator, device=self.coords.device
        )
        cut = int(val_fraction * len(self))
        return self.subset(permutation[cut:]), self.subset(permutation[:cut])

    def sample(
        self, count: int, generator: torch.Generator
    ) -> tuple[Tensor, Tensor, Tensor]:
        """A random ``(coords, power, temperature)`` batch drawn with replacement."""
        index = torch.randint(
            0, len(self), (count,), generator=generator, device=self.coords.device
        )
        return self.coords[index], self.power[index], self.temperature[index]

    def sample_power(self, count: int, generator: torch.Generator) -> Tensor:
        """``[count, 1]`` branch inputs drawn from the powers present in the corpus."""
        values = self.powers
        index = torch.randint(
            0, values.numel(), (count,), generator=generator, device=values.device
        )
        return values[index].reshape(count, 1)
