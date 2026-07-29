"""Training curves for cpimlp at two settings of the physics weights.

Companion to ``reports/20260729-1545_cpimlp-physics-weight-ablation``, which asked what
the trained fields look like. This one asks what the optimiser was doing to get there.

The six runs are the same: three temporal-exclusion conditions crossed with
``w_pde = w_bc = w_ic`` at 1.0 and at 1e-4, ``w_data = 1.0`` throughout.

**Every component the loop logs is unweighted.** ``PINNLoss.forward`` puts the raw
residuals in ``components`` and applies the weights only to the sum
(``models/cpimlp/loss.py``), and ``share/training.py`` logs ``loss/<name>`` straight from
that dict. So ``loss/data``, ``loss/pde``, ``loss/ic`` and the rest are directly
comparable between the two settings even though ``loss/total`` is not -- the total is the
one place the weights land, and it shrinks by construction when three of the four drop to
1e-4.

Read the scalars out of the archive rather than the live ``runs/`` directory, which only
ever holds what is currently being watched.

    python make-figures.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _repo() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "share" / "registry.py").is_file():
            return candidate
    raise SystemExit("cannot locate the repository root from this script's path")


REPO = _repo()
ARCHIVE = REPO / "archive"
OUT = Path(__file__).resolve().parent

STEM = "100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60"

# (key, title, entry at w=1.0, entry at w=1e-4)
CONDITIONS = [
    ("included", "all snapshots",
     f"20260728-165207_cpimlp_{STEM}",
     f"20260729-152952_cpimlp_{STEM}-phys1e-4"),
    ("no_t0", "t=0 excluded",
     f"20260728-170003_cpimlp_{STEM}-no-t0",
     f"20260729-152952_cpimlp_{STEM}-no-t0-phys1e-4"),
    ("no_t0_t04", "t=0, t=0.4 excluded",
     f"20260728-170759_cpimlp_{STEM}-no-t0-t0p4",
     f"20260729-152952_cpimlp_{STEM}-no-t0-t0p4-phys1e-4"),
]

BASELINE = "w = 1.0"
ABLATED = "w = 1e-4"
COLOURS = {BASELINE: "#1f77b4", ABLATED: "#d62728"}

# bottom and surrounding are left out of the grid: both sit near 1e-7 for every run and
# contribute about 1% of the objective, so they say nothing the other four do not.
TERMS = [
    ("loss/data", "data residual", "labelled temperatures"),
    ("loss/pde", "PDE residual", "heat equation"),
    ("loss/ic", "IC residual", "T = T_amb at t = 0"),
    ("loss/top", "top BC residual", "laser surface balance"),
]


def scalars(entry: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """``(steps, values)`` for one tag, read out of the entry's own event file."""
    directory = entry / "tensorboard"
    if not directory.is_dir():
        raise SystemExit(f"no tensorboard/ in {entry}")
    accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0})
    accumulator.Reload()
    if tag not in accumulator.Tags()["scalars"]:
        raise SystemExit(f"{entry.name} has no {tag}")
    events = accumulator.Scalars(tag)
    return (
        np.array([e.step for e in events]),
        np.array([e.value for e in events], dtype=float),
    )


def main() -> None:
    series: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for key, _title, baseline_name, ablated_name in CONDITIONS:
        for label, name in ((BASELINE, baseline_name), (ABLATED, ablated_name)):
            entry = ARCHIVE / name
            for tag, _short, _note in TERMS:
                series[(key, label, tag)] = scalars(entry, tag)
            print(f"[read] {name}")

    _grid(series, OUT / "loss-components.png")
    _data_only(series, OUT / "data-loss.png")

    # ---- csv ----------------------------------------------------------------
    steps = series[(CONDITIONS[0][0], BASELINE, "loss/data")][0]
    columns = ["step"]
    for key, _t, _b, _a in CONDITIONS:
        for tag, _short, _note in TERMS:
            stem = tag.split("/")[1]
            columns += [f"{key}_{stem}_w1", f"{key}_{stem}_w1e4"]
    with open(OUT / "loss-components.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index, step in enumerate(steps):
            row = [int(step)]
            for key, _t, _b, _a in CONDITIONS:
                for tag, _short, _note in TERMS:
                    row.append(f"{series[(key, BASELINE, tag)][1][index]:.6e}")
                    row.append(f"{series[(key, ABLATED, tag)][1][index]:.6e}")
            writer.writerow(row)

    # ---- json ---------------------------------------------------------------
    payload = {
        "model": "cpimlp",
        "note": "components are logged unweighted; loss/total is not comparable across settings",
        "steps": [int(s) for s in steps],
        "entries": {
            key: {BASELINE: baseline, ABLATED: ablated}
            for key, _title, baseline, ablated in CONDITIONS
        },
        "series": {
            f"{key}|{label}|{tag}": [float(v) for v in values]
            for (key, label, tag), (_steps, values) in series.items()
        },
    }
    (OUT / "loss-components.json").write_text(json.dumps(payload, indent=2))

    # ---- the numbers the README quotes --------------------------------------
    print("\n=== final value at step 1000, and the ratio between settings ===")
    print(f"{'condition':<22} {'term':<16} {'w=1.0':>12} {'w=1e-4':>12} {'ratio':>9}")
    for key, title, _b, _a in CONDITIONS:
        for tag, short, _note in TERMS:
            base = series[(key, BASELINE, tag)][1][-1]
            abl = series[(key, ABLATED, tag)][1][-1]
            ratio = abl / base if base else float("nan")
            print(f"{title:<22} {short:<16} {base:12.4e} {abl:12.4e} {ratio:8.2f}x")
        print()

    print(f"[written] {OUT}")


def _grid(series, path: Path) -> None:
    """One row per residual, one column per condition; both settings in every cell."""
    fig, axes = plt.subplots(len(TERMS), len(CONDITIONS), figsize=(14, 12), sharex=True)
    for row, (tag, short, note) in enumerate(TERMS):
        for column, (key, title, _b, _a) in enumerate(CONDITIONS):
            axis = axes[row][column]
            for label in (BASELINE, ABLATED):
                steps, values = series[(key, label, tag)]
                axis.semilogy(steps, values, color=COLOURS[label], linewidth=1.5,
                              label=label)
            axis.grid(alpha=0.25, which="both")
            if row == 0:
                axis.set_title(title, fontsize=11)
            if column == 0:
                axis.set_ylabel(f"{short}\n({note})", fontsize=9)
            if row == len(TERMS) - 1:
                axis.set_xlabel("iteration")
    axes[0][0].legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.suptitle(
        "cpimlp training residuals, unweighted -- physics weights 1.0 vs 1e-4",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[figure] {path.name}")


def _data_only(series, path: Path) -> None:
    """The data residual alone, which is the term whose weight never moved."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for axis, (key, title, _b, _a) in zip(axes, CONDITIONS):
        for label in (BASELINE, ABLATED):
            steps, values = series[(key, label, "loss/data")]
            axis.semilogy(steps, values, color=COLOURS[label], linewidth=1.8, label=label)
        axis.set_title(title)
        axis.set_xlabel("iteration")
        axis.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("data residual (unweighted)")
    axes[0].legend(loc="upper right", framealpha=0.95)
    fig.suptitle(
        "cpimlp data residual -- w_data = 1.0 in every run, so these compare directly",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[figure] {path.name}")


if __name__ == "__main__":
    main()
