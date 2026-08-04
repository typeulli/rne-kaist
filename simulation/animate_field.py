"""Play a dataset back: the top face heating up as the beam walks its toolpath.

A snapshot shows where the melt pool is. What it cannot show is the thing the
toolpath was introduced to produce -- how long the metal beside a track waits
before its neighbour arrives, how far the trail has faded by the time the beam
comes back past it, what the plate looks like during the seconds a raster spends
travelling dark. Those are differences in *time*, so they want playing rather
than plotting.

Frames are the solver's own snapshots, one per ``snap_dt``, with no
interpolation between them: at 10 mm/s and 0.1 s apart the beam moves 1 mm a
frame against a 3 mm spot, which overlaps enough to read as motion without
inventing any. Given several runs it lays them out side by side on one clock and
one colour scale, so the four patterns can be watched against each other.

    python simulation/animate_field.py --runs data/torch_*-serpentine --power 250
    python simulation/animate_field.py --runs data/torch_20260804-* --power 250 \
        --out "D:/Home/Downloads/toolpaths.mp4"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import toolpath  # noqa: E402
from share.grid import T_AMB, load_run  # noqa: E402

INK = "#52514e"


def settings(config: dict) -> dict:
    """One flat view of a run's ``config.json``, whichever way it was written.

    ``share/migrate.py`` reconstructed the configs of the runs that predate the
    solver writing one, and it keeps what it read off the files apart from what it
    assumed -- so ``domain_mm`` and the beam sit a level down, in two different
    places. Flattening both levels here keeps that shape out of the rest of the
    file; the values read off the files win where the two overlap.
    """
    flat = dict(config)
    flat.update(config.get("assumed_solver_defaults", {}))
    flat.update(config.get("read_from_files", {}))
    return flat


class Panel:
    """One run's surface, its toolpath, and the beam riding on it."""

    def __init__(self, ax, run, power: float, vmax: float, trail_dt: float = 0.01):
        self.run = run
        config = settings(run.config)
        self.path = toolpath.from_beam(
            config["beam"], config.get("total_t_s", float(run.t[-1]))
        )
        self.surface = run.dT(run.index_of(power))[:, :, :, -1] + T_AMB
        self.name = self.path.name

        spacing = run.spacing
        extent = [
            run.x[0] - spacing / 2, run.x[-1] + spacing / 2,
            run.y[0] - spacing / 2, run.y[-1] + spacing / 2,
        ]
        self.image = ax.imshow(
            self.surface[0].T, origin="lower", extent=extent, cmap="inferno",
            vmin=T_AMB, vmax=vmax, interpolation="nearest", zorder=1,
        )

        # The path is sampled once, finely, and the trail is drawn by revealing a
        # prefix of it -- redrawing a LineCollection every frame would cost more
        # than the field does. Dark stretches are held as NaN so the trail breaks
        # there instead of drawing a line the laser never wrote.
        steps = max(2, int(round(self.path.duration / trail_dt)) + 1)
        self.trail_t = np.linspace(0.0, self.path.duration, steps)
        tx, ty, lit = self.path.position(self.trail_t)
        self.trail_x = np.where(lit, tx, np.nan)
        self.trail_y = np.where(lit, ty, np.nan)

        ax.plot(self.trail_x, self.trail_y, color="white", alpha=0.16,
                linewidth=1.0, zorder=2)
        (self.trail,) = ax.plot([], [], color="white", alpha=0.5, linewidth=1.2, zorder=3)
        (self.beam,) = ax.plot([], [], "o", mfc="none", mec="white", ms=13, mew=1.8,
                               zorder=4)

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7, colors=INK)
        for spine in ax.spines.values():
            spine.set_color(INK)
        self.title = ax.set_title("", fontsize=10, family="monospace")

    def draw(self, t: float) -> None:
        """Show this run at wall time ``t``, holding the last frame once it ends."""
        j = int(np.argmin(np.abs(self.run.t - t)))
        self.image.set_data(self.surface[j].T)

        shown = self.trail_t <= min(t, self.path.duration)
        self.trail.set_data(self.trail_x[shown], self.trail_y[shown])

        bx, by, lit = self.path.position(t)
        self.beam.set_data([float(bx)], [float(by)])
        self.beam.set_markeredgecolor("white" if lit else "#8a8886")
        self.beam.set_alpha(1.0 if lit else 0.55)

        over = t > self.path.duration
        state = "cooling" if over else ("lit" if lit else "dark")
        self.title.set_text(
            f"{self.name}   {self.run.t[j]:5.2f}s  {state:7s}  "
            f"{self.surface[j].max():6.0f}K"
        )


def animate(runs, power: float, out: Path, fps: int) -> Path:
    vmax = 0.0
    for run in runs:
        vmax = max(vmax, float(run.dT(run.index_of(power)).max()) + T_AMB)

    cols = 1 if len(runs) == 1 else 2
    rows = int(np.ceil(len(runs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols + 1.4, 5.4 * rows + 0.9),
                             constrained_layout=True)
    panels = [Panel(ax, run, power, vmax) for ax, run in zip(np.ravel([axes]), runs)]
    for ax in np.ravel([axes])[len(runs):]:
        ax.axis("off")

    bar = fig.colorbar(panels[0].image, ax=axes, shrink=0.6, pad=0.015)
    bar.set_label("T [K] on the top face", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    domain = settings(runs[0].config)["domain_mm"]
    fig.suptitle(
        f"{power:.0f} W on a "
        f"{domain[0]:g} x {domain[1]:g} x {domain[2]:g} mm plate, "
        f"{runs[0].spacing:g} mm grid",
        fontsize=12,
    )

    # One clock for all of them, at the cadence the solver stored. A run that
    # finishes early holds its last frame and keeps cooling, which is the honest
    # thing to show and also the interesting one.
    snap_dt = min(run.snap_dt for run in runs)
    span = max(float(run.t[-1]) for run in runs)
    times = np.arange(0.0, span + 0.5 * snap_dt, snap_dt)

    def update(k):
        for panel in panels:
            panel.draw(float(times[k]))
        return []

    anim = FuncAnimation(fig, update, frames=len(times), blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer="ffmpeg", fps=fps, dpi=150,
              savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True,
                    help="one or more solver run directories under data/")
    ap.add_argument("--power", type=float, default=250.0)
    ap.add_argument("--fps", type=int, default=12,
                    help="10 is real time at snap_dt = 0.1 s (default: 12)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    runs = [load_run(d) for d in a.runs]
    for run in runs:
        print(f"{run.dir.name}  {run.shape}  {run.t[-1]:.2f} s")
    print(f"wrote {animate(runs, a.power, a.out, a.fps)}")
