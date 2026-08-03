"""Plot the temperature profile along the scan line: T against x at fixed y and z.

Where ``visualize.py`` shows a whole slice as an image, this cuts a single line
out of it -- the one running down the middle of the laser track -- so the melt
pool's peak height and width can be read off directly rather than inferred from
a colour. One row per requested time: the profile on the left, the signed error
on the right.

Beneath them one panel tracks the peak temperature on the *whole* plane -- not
just the line -- at every time step the solver stored, solver against model.
Three cuts at three instants cannot say whether the model's peak drifts as the
laser crosses the plate, or whether it holds at the instants that happened to be
plotted and wanders between them; this does, and the vertical rules mark which
instants the rows above cut. The errors behind it are printed to the console
rather than drawn: they live on a scale two orders below the temperatures, and
carrying both in one panel cost the comparison the panel is for.

The default ``--y 5.0`` is the scan line and the default depth is the top
surface, which is where the laser deposits its energy and where the peak lives.

The model is reached only through its agent's ``predict_at``, so the laser and
material constants are taken as command-line inputs rather than imported from
any one model's ``loss.py``.

Examples::

    python scanline.py --model gpidon --checkpoint best.pt --power 200
    python scanline.py --model gpidon --checkpoint best.pt --power 250 --gaussian --z 5.5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from share import caption
from share.agent import BaseAgent
from share.corpus import MM, DEFAULT_DATA_DIR, Grid, find_grid
from share.registry import available, build_agent
from share.utils import checkpoint_stamp, load_checkpoint, resolve_device, resolve_figure_path
from share.fields import predict

# Categorical slots 1 and 8 of the reference palette; worst-case CVD dE 96.7.
# Line style carries the same distinction, so colour is never the only cue.
TRUTH_COLOUR = "#2a78d6"
PREDICTION_COLOUR = "#eb6834"
INK_SECONDARY = "#52514e"

# Defaults matching the calibrated constants in models/gpidon/loss.py.
AMBIENT_TEMPERATURE = 298.0  # [K]
BEAM_RADIUS = 1.6971  # [mm], 1/e^2


@dataclass
class GaussianFit:
    """A ``T_amb + amplitude * exp(-2 (x - centre)^2 / width^2)`` fit of one profile.

    The ``1/e^2`` convention matches the fitted beam radius, so ``width`` is
    directly comparable to the beam that deposited the energy.
    """

    amplitude: float  # [K] above ambient
    centre: float  # [m]
    width: float  # [m], 1/e^2 radius
    r_squared: float
    ambient: float  # [K]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        exponent = -2.0 * (x - self.centre) ** 2 / self.width**2
        return self.ambient + self.amplitude * np.exp(exponent)


def fit_gaussian(
    x: np.ndarray,
    temperature: np.ndarray,
    window: float,
    ambient: float,
    beam_radius: float,
) -> GaussianFit | None:
    """Least-squares fit around the profile's own peak, or None if it does not converge.

    Only points within ``window`` of the peak are used. The trailing thermal wake
    is not Gaussian, so fitting the whole line would let the tail set the width;
    restricting to a symmetric window measures the peak itself. Truth and
    prediction get the same treatment, so the comparison between them is fair.
    """
    from scipy.optimize import curve_fit

    def model(coord: np.ndarray, amplitude: float, centre: float, width: float) -> np.ndarray:
        return ambient + amplitude * np.exp(-2.0 * (coord - centre) ** 2 / width**2)

    peak = int(np.argmax(temperature))
    selected = np.abs(x - x[peak]) <= window
    if selected.sum() < 4:  # three parameters need at least four points
        return None

    guess = (temperature[peak] - ambient, x[peak], beam_radius)
    try:
        parameters, _ = curve_fit(
            model, x[selected], temperature[selected], p0=guess, maxfev=10000
        )
    except RuntimeError:
        return None

    residual = temperature[selected] - model(x[selected], *parameters)
    total = temperature[selected] - temperature[selected].mean()
    r_squared = 1.0 - float((residual**2).sum() / (total**2).sum())
    amplitude, centre, width = parameters
    return GaussianFit(float(amplitude), float(centre), abs(float(width)), r_squared, ambient)


def layer_index(grid: Grid, depth: float | None) -> int:
    """The ``z`` index the profiles are cut at; the top surface when ``depth`` is None."""
    return len(grid.z) - 1 if depth is None else int(np.argmin(np.abs(grid.z - depth)))


def surface_error_history(
    grid: Grid, agent: BaseAgent, depth: float | None
) -> tuple[np.ndarray, ...]:
    """``(t, max_abs_error, rmse, peak_truth, peak_prediction)`` over the plane at ``depth``.

    The rows above cut one line out of that plane at three chosen instants; this
    scores the entire plane at *every* instant the solver stored. The worst error
    on the surface need not sit on the scan line -- it can appear off-axis or at a
    time between the sampled ones -- and a per-row maximum cannot show either.

    The two peak temperatures ride along because the error alone cannot say what
    it is an error *in*: a 150 K miss on a 1900 K melt pool and the same miss on a
    400 K tail are different failures, and the peaks put the error next to the
    quantity it is measured against.
    """
    layer = layer_index(grid, depth)
    mesh_x, mesh_y = np.meshgrid(grid.x, grid.y, indexing="ij")
    flat_x, flat_y = mesh_x.reshape(-1), mesh_y.reshape(-1)
    height = np.full(flat_x.shape, grid.z[layer])

    worst, rmse, peak_truth, peak_prediction = [], [], [], []
    for index, time in enumerate(grid.t):
        coords = np.stack(
            [flat_x, flat_y, height, np.full(flat_x.shape, time)], axis=-1
        )
        # stored as [t, z, y, x]; the meshgrid above is (x, y), hence the transpose
        truth = grid.temperature[index, layer].T.reshape(-1)
        prediction = predict(agent, coords, grid.power)
        error = prediction - truth
        worst.append(float(np.abs(error).max()))
        rmse.append(float(np.sqrt((error**2).mean())))
        peak_truth.append(float(truth.max()))
        peak_prediction.append(float(prediction.max()))
    return (
        grid.t,
        np.array(worst),
        np.array(rmse),
        np.array(peak_truth),
        np.array(peak_prediction),
    )


def line_coords(
    grid: Grid, time: float, track_y: float, depth: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Return ``(x[nx], coords[nx,4], truth[nx], actual)`` along the scan line."""
    time_index = int(np.argmin(np.abs(grid.t - time)))
    row = int(np.argmin(np.abs(grid.y - track_y)))
    layer = layer_index(grid, depth)

    coords = np.stack(
        [
            grid.x,
            np.full(grid.x.shape, grid.y[row]),
            np.full(grid.x.shape, grid.z[layer]),
            np.full(grid.x.shape, grid.t[time_index]),
        ],
        axis=-1,
    )
    actual = {
        "t": float(grid.t[time_index]),
        "y": float(grid.y[row]),
        "z": float(grid.z[layer]),
    }
    return grid.x, coords, grid.temperature[time_index, layer, row, :], actual


def trained_cuts(
    grid: Grid, times: list[float], trained_from: float | None
) -> list[float]:
    """The requested cut times, moved forward off any step the run never saw.

    ``--exclude`` drops leading steps and contracts the domain with them, so a
    snapshot cut before ``trained_from`` is the network extrapolating, not fitting.
    Spending a row of the figure on that answers a question nobody asked: the
    default cuts land at 0.4 / 1.6 / 2.4 s, and a run excluding two steps starts at
    0.8, so the top row would show an extrapolation where every other run shows a
    fit -- and the three would not be comparable down the column.

    Each moved time lands on the earliest stored step at or after ``trained_from``,
    then on the next one along if that is already taken, so three requested cuts
    stay three distinct rows.
    """
    if trained_from is None:
        return list(times)

    stored = [float(t) for t in grid.t]
    available = [t for t in stored if t >= trained_from - 1e-9]
    if not available:
        return list(times)

    moved: list[float] = []
    for time in times:
        snapped = min(stored, key=lambda candidate: abs(candidate - time))
        if snapped >= trained_from - 1e-9:
            moved.append(time)
            continue
        # The earliest trained step that this figure is not already cutting at.
        taken = {min(stored, key=lambda c: abs(c - t)) for t in moved}
        replacement = next((t for t in available if t not in taken), available[0])
        print(
            f"  [cut] t = {snapped:.2f}s was excluded from training; "
            f"cutting at {replacement:.2f}s instead"
        )
        moved.append(replacement)
    return moved


def draw(
    grid: Grid,
    agent: BaseAgent,
    model_name: str,
    times: list[float],
    track_y: float,
    depth: float | None,
    gaussian_window: float | None = None,
    ambient: float = AMBIENT_TEMPERATURE,
    beam_radius: float = BEAM_RADIUS * MM,
    trained_from: float | None = None,
    config: dict | None = None,
    peak_ylim: tuple[float, float] | None = None,
) -> Figure:
    """Render one profile/error row per time, plus the surface-error history below.

    ``trained_from`` is the earliest time the run was fitted on -- ``--exclude``
    drops the steps before it and the domain contracts with them, so everything
    earlier is outside the range the network was normalised over and it is free to
    do anything at all there. It does: a run excluding two steps predicts 1693 K at
    t = 0 where the plate is at 298 K. That is extrapolation, not error, and left
    unmarked it takes the whole error axis with it and buries the region the run is
    actually answerable for. Pass it and the untrained span is shaded, labelled, and
    kept off the axis limits.

    ``config`` is the run's ``config.json``, and becomes the settings line of the
    header. Without it the header still names the model; see :mod:`share.caption`.

    ``peak_ylim`` pins the peak-temperature panel to a fixed window instead of
    fitting it to this run. Pass it when the figure will be read beside others.
    """
    times = trained_cuts(grid, times, trained_from)

    # GridSpec rather than plt.subplots: the history row spans both columns and is
    # plotted against time, so it cannot share the x axis the rows above use.
    figure = plt.figure(figsize=(12, 3.1 * len(times) + 2.7), constrained_layout=True)
    spec = figure.add_gridspec(len(times) + 1, 2)
    axes = np.empty((len(times), 2), dtype=object)
    for row in range(len(times)):
        for column in range(2):
            axes[row, column] = figure.add_subplot(
                spec[row, column],
                sharex=None if row == 0 and column == 0 else axes[0, 0],
            )
            if row < len(times) - 1:
                axes[row, column].tick_params(labelbottom=False)
    history_axis = figure.add_subplot(spec[-1, :])

    # The cut is the same for every row, so name it once from the first probe.
    *_, placement = line_coords(grid, times[0], track_y, depth)

    for row, time in enumerate(times):
        x, coords, truth, actual = line_coords(grid, time, track_y, depth)
        prediction = predict(agent, coords, grid.power)
        error = prediction - truth

        rmse = float(np.sqrt((error**2).mean()))
        worst = float(np.abs(error).max())
        peak_gap = float(prediction.max() - truth.max())
        print(
            f"  t = {actual['t']:4.2f}s  RMSE = {rmse:8.3f} K   max |error| = {worst:9.3f} K"
            f"   peak {truth.max():7.1f} -> {prediction.max():7.1f} K ({peak_gap:+.1f})"
        )

        profile_axis, error_axis = axes[row]
        profile_axis.plot(
            x / MM, truth, color=TRUTH_COLOUR, linewidth=1.8, label="simulation"
        )
        profile_axis.plot(
            x / MM,
            prediction,
            color=PREDICTION_COLOUR,
            linewidth=1.8,
            linestyle="--",
            label=model_name,
        )
        if gaussian_window is not None:
            dense = np.linspace(x[0], x[-1], 800)
            for series, colour, temperatures in (
                ("simulation", TRUTH_COLOUR, truth),
                (model_name, PREDICTION_COLOUR, prediction),
            ):
                fit = fit_gaussian(x, temperatures, gaussian_window, ambient, beam_radius)
                if fit is None:
                    print(f"    {series:14s} gaussian fit did not converge")
                    continue
                inside = np.abs(dense - fit.centre) <= gaussian_window
                profile_axis.plot(
                    dense[inside] / MM,
                    fit.evaluate(dense[inside]),
                    color=colour,
                    linewidth=1.0,
                    linestyle=":",
                    label=f"{series}, gaussian fit" if row == 0 else None,
                )
                print(
                    f"    {series:14s} gaussian: amplitude {fit.amplitude:7.1f} K"
                    f"   centre {fit.centre / MM:6.3f} mm"
                    f"   width {fit.width / MM:5.3f} mm"
                    f"   R^2 {fit.r_squared:.4f}"
                )

        profile_axis.set_ylabel("T [K]")
        untrained = trained_from is not None and actual["t"] < trained_from - 1e-9
        title = f"t = {actual['t']:.2f} s   RMSE {rmse:.1f} K"
        if untrained:
            title += "   -- excluded from training"
        profile_axis.set_title(
            title, fontsize=10, color=PREDICTION_COLOUR if untrained else "black"
        )
        if row == 0:
            profile_axis.legend(frameon=False, fontsize=8)

        error_axis.axhline(0.0, color=INK_SECONDARY, linewidth=0.8)
        error_axis.plot(x / MM, error, color=INK_SECONDARY, linewidth=1.5)
        error_axis.fill_between(
            x / MM, error, 0.0, color=INK_SECONDARY, alpha=0.12, linewidth=0
        )
        error_axis.set_ylabel("prediction - simulation [K]")
        error_axis.set_title(f"max |error| {worst:.0f} K", fontsize=10)

        for axis in (profile_axis, error_axis):
            axis.grid(alpha=0.25, linewidth=0.6)
            axis.spines[["top", "right"]].set_visible(False)

    for axis in axes[-1]:
        axis.set_xlabel("x [mm]")

    depth_label = (
        "top surface" if depth is None else f"z = {placement['z'] / MM:.2f} mm"
    )

    history = surface_error_history(grid, agent, depth)
    history_t, history_worst, history_rmse, peak_truth, peak_prediction = history
    print(f"  {depth_label}, every stored time step:")
    for values in zip(history_t, history_worst, history_rmse, peak_truth, peak_prediction):
        time, worst_value, rmse_value, truth_peak, model_peak = values
        print(
            f"    t = {time:4.2f}s  max |error| = {worst_value:9.3f} K"
            f"   RMSE = {rmse_value:8.3f} K"
            f"   peak {truth_peak:7.1f} -> {model_peak:7.1f} K ({model_peak - truth_peak:+.1f})"
        )

    # One quantity, one axis. This panel used to carry the error curves as well, on
    # a left axis with the temperatures pushed onto a twin -- but what it exists to
    # answer is whether the model's peak tracks the solver's over the scan, and two
    # curves on a second scale crossing through them is the wrong way to ask that.
    # The errors are still printed above and still drawn per instant in the rows.
    # Solid is the solver and dashed the model, the same pairing the rows use.
    peak_lines = [
        history_axis.plot(
            history_t, peak_truth, color=TRUTH_COLOUR, linewidth=1.8,
            marker="o", markersize=4, label="simulation",
        )[0],
        history_axis.plot(
            history_t, peak_prediction, color=PREDICTION_COLOUR, linewidth=1.8,
            linestyle="--", marker="s", markersize=3.5, label=model_name,
        )[0],
    ]
    # Tie the curves back to the rows above: these are the instants they cut.
    for time in times:
        nearest = float(history_t[int(np.argmin(np.abs(history_t - time)))])
        history_axis.axvline(nearest, color=INK_SECONDARY, linewidth=0.9, alpha=0.35)

    trained = np.ones_like(history_t, dtype=bool)
    if trained_from is not None:
        trained = history_t >= trained_from - 1e-9
    excluded = ~trained

    # Scale to the steps that have a melt pool in them and were trained on, which
    # is where the two curves can disagree about anything. The other steps are
    # plotted in full and simply leave the frame:
    #
    #   t = 0 is the plate before the laser reaches it, uniformly ambient. Scaled
    #   in, that one point stretches the axis over 1400 K and presses the pool --
    #   where the curves differ by tens of K -- into a single line.
    #
    #   Steps before ``trained_from`` are outside the domain the network was
    #   normalised over, so it is free to do anything there and does: a run
    #   excluding two steps predicts 1693 K where the plate is at 298 K.
    heated = peak_truth > ambient + 50.0
    focus = heated & trained
    if int(focus.sum()) < 2:
        focus = trained
    #
    # ``peak_ylim`` overrides all of that with a window fixed by the caller. Auto
    # scaling is right for a figure read on its own and wrong for a folder of them:
    # a model 60 K high and a model 60 K low both fill their own frame, and the two
    # look alike until you read the ticks.
    visible = np.concatenate([peak_truth[focus], peak_prediction[focus]])
    low, high = float(visible.min()), float(visible.max())
    pad = max(0.05 * (high - low), 1.0)
    if peak_ylim is not None:
        low, high = float(peak_ylim[0]), float(peak_ylim[1])
        pad = 0.0
    history_axis.set_ylim(low - pad, high + pad)

    # A curve that runs off the bottom is obvious; say what it ran off to, so the
    # ramp is read as the plate heating up rather than as data going missing.
    cold = peak_truth < low - pad
    if cold.any():
        history_axis.text(
            float(history_t[int(np.argmax(cold))]),
            low - pad * 0.85,
            f"ambient before the laser arrives ({peak_truth[cold].min():.0f} K)",
            fontsize=7.5,
            color=INK_SECONDARY,
            va="bottom",
            ha="left",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
        )

    if excluded.any() and trained.any():
        history_axis.axvspan(
            float(history_t[0]) - 0.05,
            float(trained_from),
            color=INK_SECONDARY,
            alpha=0.10,
            zorder=0,
            linewidth=0,
        )
        note = "excluded from training"
        # Say so when the excluded prediction left the frame, rather than letting a
        # curve that simply stops be read as a curve that agreed.
        dropped = peak_prediction[excluded]
        beyond = np.maximum(dropped - high, low - dropped)
        if beyond.max() > 0.0:
            furthest = float(dropped[int(np.argmax(beyond))])
            note += f"\n({model_name} peak {furthest:.0f} K, off scale)"
        history_axis.text(
            float(history_t[0]),
            high + pad * 0.85,
            note,
            fontsize=7.5,
            color=PREDICTION_COLOUR,
            va="top",
            ha="left",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
        )

    # The value at every marker, written out. The curves answer "does it drift";
    # the numbers answer "by how much, here", which is the question that gets asked
    # next and otherwise gets answered by measuring against the gridlines.
    # Each label sits on the far side of its own point from the other curve, so the
    # pair never writes over itself when the two cross.
    span = (high - low) + 2.0 * pad
    for index, time in enumerate(history_t):
        above = peak_prediction[index] >= peak_truth[index]
        for value, colour, on_top in (
            (peak_truth[index], TRUTH_COLOUR, not above),
            (peak_prediction[index], PREDICTION_COLOUR, above),
        ):
            if not (low - pad <= value <= high + pad):  # off the frame, and noted there
                continue
            # A point near the edge of the frame has no room on its outer side, so
            # the label goes inward even if that is the side the other curve is on.
            if on_top and (high + pad) - value < 0.15 * span:
                on_top = False
            elif not on_top and value - (low - pad) < 0.15 * span:
                on_top = True
            history_axis.annotate(
                f"{value:.0f}",
                (time, value),
                textcoords="offset points",
                xytext=(0, 7 if on_top else -13),
                ha="center",
                fontsize=6.5,
                color=colour,
            )

    history_axis.set_xlabel("t [s]")
    history_axis.set_ylabel("peak T on the plane [K]")
    history_axis.set_title(
        f"{depth_label}: peak temperature over the whole plane at every stored time",
        fontsize=10,
    )
    # Below the axes rather than inside it: the two curves run flat across the top
    # of the frame once the pool is established, and that is where a legend goes.
    history_axis.legend(
        peak_lines,
        [line.get_label() for line in peak_lines],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    history_axis.grid(alpha=0.25, linewidth=0.6)
    history_axis.spines[["top", "right"]].set_visible(False)
    caption.stamp(
        figure,
        model_name,
        config,
        subject=f"P = {grid.power:.0f} W   y = {placement['y'] / MM:.2f} mm ({depth_label})",
    )
    return figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", default="gpidon", choices=available(), help="which model to load"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--power", type=float, required=True)
    parser.add_argument("--times", type=float, nargs="+", default=[0.5, 1.5, 2.5])
    parser.add_argument("--y", type=float, default=5.0, help="scan-line y in mm")
    parser.add_argument(
        "--z", type=float, default=None, help="depth in mm; defaults to the top surface"
    )
    parser.add_argument(
        "--gaussian",
        action="store_true",
        help="overlay a 1/e^2 gaussian fitted to each peak",
    )
    parser.add_argument(
        "--beam-radius",
        type=float,
        default=BEAM_RADIUS,
        help="1/e^2 beam radius in mm, the initial guess of the gaussian fit",
    )
    parser.add_argument(
        "--ambient", type=float, default=AMBIENT_TEMPERATURE, help="T_amb in K"
    )
    parser.add_argument(
        "--fit-window",
        type=float,
        default=2.5 * BEAM_RADIUS,
        help="half-width in mm of the fit window around the peak",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="save path; a bare filename or omitting this lands under figures/",
    )
    parser.add_argument(
        "--trained-from",
        type=float,
        default=None,
        metavar="T",
        help="the earliest time the run was fitted on (--exclude moves it forward). "
        "Steps before it are shaded and kept off the error axis, since the model "
        "extrapolates there rather than errs",
    )
    parser.add_argument(
        "--peak-ylim",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="pin the peak-temperature panel to this window in K instead of fitting "
        "it to this run. Pass the same pair to every figure in a set, or a model "
        "60 K high and a model 60 K low will each fill their own frame and look alike",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    grid = find_grid(args.data_dir, args.power)
    agent = build_agent(args.model, args.checkpoint, device=device)
    checkpoint = load_checkpoint(args.checkpoint)
    print(
        f"[load] {args.checkpoint.name}: step {checkpoint['step']}, "
        f"val RMSE {checkpoint['val_rmse']:.3f} K"
    )
    print(f"[load] {grid.name}: {grid.temperature.shape} at P = {grid.power} W")

    figure = draw(
        grid,
        agent,
        args.model,
        args.times,
        args.y * MM,
        None if args.z is None else args.z * MM,
        args.fit_window * MM if args.gaussian else None,
        ambient=args.ambient,
        beam_radius=args.beam_radius * MM,
        trained_from=args.trained_from,
        # The checkpoint sits in its archive entry, and the entry's config.json is
        # what the run was actually launched with -- so a figure re-rendered here
        # carries the same settings line as the one drawn at training time.
        config=caption.find(args.checkpoint),
        peak_ylim=None if args.peak_ylim is None else tuple(args.peak_ylim),
    )

    out = resolve_figure_path(
        args.out,
        args.model,
        f"P{args.power:g}",
        "line",
        stamp=checkpoint_stamp(args.checkpoint),
    )
    figure.savefig(out, dpi=140)
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
