"""Draw the toolpaths: where the beam goes, in what order, and where it goes dark.

Two views, because a scan pattern is two things at once.

The **map** is the pattern as it sits on the plate. Colour along a track is the
time the beam was there, so the order the tracks were laid can be read off the
figure rather than inferred from the arrows -- and where a pattern returns to its
own neighbourhood, the map shows a cool track running beside a warm one, which is
the whole reason to care which pattern was used. Dark travel is drawn dashed and
grey: it takes time and covers ground but deposits nothing.

The **timeline** is the same path as ``x(t)`` and ``y(t)``. It is the honest view
of what changes for the solver, which never sees the plate from above -- it asks
for a beam centre at a time and gets two numbers. A single straight pass is one
ramp and one flat line on this plot; every pattern here is neither, and the
stretches shaded grey are the ones where the source term is switched off
entirely.

    python simulation/plot_toolpath.py --domain 20 20 --hatch 3
    python simulation/plot_toolpath.py --domain 40 10 --hatch 3 --tag 40x10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from toolpath import PATTERNS, Toolpath, build, scan_area

REPO = Path(__file__).resolve().parent.parent

# Time is a magnitude, so it takes a single-hue sequential ramp, and a different
# one from the two share/plotting.py already spends: `inferno` means temperature
# there and `viridis` means a spectrum. `cividis` is neither, and is CVD-safe.
TIME_CMAP = "cividis"
INK = "#52514e"
DARK_TRAVEL = "#9a9895"
X_COLOUR = "#0072b2"  # Okabe-Ito blue
Y_COLOUR = "#e69f00"  # Okabe-Ito orange


def _map(ax, path: Toolpath, domain, margin: float, t_max: float) -> LineCollection:
    """One pattern on the plate, tracks coloured by when the beam was on them."""
    width, height = domain
    x0, y0, x1, y1 = scan_area(domain, margin)

    # The margin is shown as a change of fill rather than an outline: an outline
    # around the scan area runs exactly where the outermost tracks do, and a
    # dashed rectangle sitting under a dashed dark-travel segment reads as one
    # more thing the beam did.
    ax.add_patch(plt.Rectangle((0, 0), width, height, facecolor="#e8e6e3",
                               edgecolor=INK, linewidth=1.0, zorder=0))
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#faf9f7",
                               edgecolor="none", zorder=1))

    segments, times, on = path.segments(), path.segment_times(), path.on

    if (~on).any():
        ax.add_collection(LineCollection(segments[~on], colors=DARK_TRAVEL,
                                         linestyles=(0, (4, 3)), linewidths=1.2, zorder=2))
    lit = LineCollection(segments[on], cmap=TIME_CMAP, norm=Normalize(0.0, t_max),
                         linewidths=2.6, capstyle="round", zorder=3)
    lit.set_array(times[on])
    ax.add_collection(lit)

    # An arrow per lit segment, at its midpoint. The colour ramp already carries
    # the order; these carry the direction, which is what separates the serpentine
    # from the raster and is invisible in a colour that only says "later".
    mid = segments[on].mean(axis=1)
    step = np.diff(segments[on], axis=1)[:, 0]
    unit = step / np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-12)[:, None]
    # Sized against the axes rather than against the plate, so a 40 x 10 face does
    # not get arrows two thirds as tall as the strip they sit in.
    ax.quiver(mid[:, 0], mid[:, 1], unit[:, 0], unit[:, 1],
              angles="xy", scale_units="width", scale=26.0, pivot="mid", color=INK,
              width=0.010, headwidth=4.0, headlength=4.5, zorder=4)

    ax.plot(*path.nodes[0], "o", mfc="white", mec=INK, ms=7, mew=1.4, zorder=5)
    ax.plot(*path.nodes[-1], "s", mfc=INK, mec=INK, ms=6, zorder=5)

    pad = 0.04 * max(width, height)
    ax.set_xlim(-pad, width + pad)
    ax.set_ylim(-pad, height + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]", fontsize=9)
    ax.set_ylabel("y [mm]", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(
        f"{path.name}\n{path.duration:.2f} s, {100 * path.lit_time / path.duration:.0f}% lit, "
        f"{path.lit_length:.0f} mm deposited",
        fontsize=10,
    )
    return lit


def _timeline(ax, path: Toolpath, t_max: float) -> None:
    """The same path as the solver sees it: two coordinates against time."""
    t = np.linspace(0.0, path.duration, 2000)
    x, y, _ = path.position(t)

    for a, b, on in zip(path.t_nodes[:-1], path.t_nodes[1:], path.on):
        if not on:
            ax.axvspan(a, b, color=DARK_TRAVEL, alpha=0.28, linewidth=0, zorder=0)

    ax.plot(t, x, color=X_COLOUR, linewidth=1.8, label="x", zorder=2)
    ax.plot(t, y, color=Y_COLOUR, linewidth=1.8, label="y", zorder=2)

    ax.set_xlim(0.0, t_max)
    ax.set_ylabel("mm", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(path.name, fontsize=10, loc="left")
    ax.grid(True, alpha=0.25, linewidth=0.6)


def render(paths: list[Toolpath], domain, margin: float, outdir: Path, tag: str) -> list[Path]:
    """Both figures for a set of paths, on one shared time scale."""
    outdir.mkdir(parents=True, exist_ok=True)
    t_max = max(p.duration for p in paths)
    suffix = f"-{tag}" if tag else ""
    written = []

    # The map panels are drawn to scale, so the figure has to be shaped like the
    # plate is -- otherwise a wide domain leaves most of the page blank between
    # rows of very short axes.
    rows = int(np.ceil(len(paths) / 2))
    cell = 5.0
    fig, axes = plt.subplots(
        rows, 2, figsize=(2 * cell + 1.5, rows * (max(1.6, cell * domain[1] / domain[0]) + 1.2)),
        constrained_layout=True,
    )
    mappable = None
    for ax, path in zip(np.ravel(axes), paths):
        mappable = _map(ax, path, domain, margin, t_max)
    for ax in np.ravel(axes)[len(paths):]:
        ax.axis("off")
    bar = fig.colorbar(mappable, ax=axes, shrink=0.6, pad=0.02)
    bar.set_label("time the beam passed [s]", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    fig.suptitle(
        f"laser toolpaths on a {domain[0]:g} x {domain[1]:g} mm face, "
        f"{margin:g} mm margin, {paths[0].meta['hatch_actual_mm']:.2f} mm hatch\n"
        "dashed grey: the laser is off",
        fontsize=12,
    )
    out = outdir / f"toolpaths-map{suffix}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    written.append(out)

    fig, axes = plt.subplots(len(paths), 1, figsize=(9, 2.1 * len(paths)),
                             sharex=True, constrained_layout=True)
    for ax, path in zip(np.atleast_1d(axes), paths):
        _timeline(ax, path, t_max)
    np.atleast_1d(axes)[0].legend(fontsize=8, ncols=2, loc="upper right", framealpha=0.9)
    np.atleast_1d(axes)[-1].set_xlabel("t [s]", fontsize=9)
    fig.suptitle(
        "the beam centre against time -- what the solver actually asks for\n"
        "shaded: the laser is off",
        fontsize=12,
    )
    out = outdir / f"toolpaths-timeline{suffix}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    written.append(out)

    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", type=float, nargs=2, default=[20.0, 20.0], metavar=("W", "H"))
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--hatch", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--jump-speed", type=float, default=30.0)
    ap.add_argument("--tag", type=str, default="", help="suffix on the figure names")
    ap.add_argument("--outdir", type=Path, default=REPO / "simulation" / "toolpaths")
    a = ap.parse_args()

    paths = [
        build(name, a.domain, a.hatch, a.speed, a.jump_speed, a.margin) for name in PATTERNS
    ]
    for path in paths:
        print(path)
    for out in render(paths, a.domain, a.margin, a.outdir, a.tag):
        print(f"wrote {out}")
