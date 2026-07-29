"""Peak temperature against time for cpimlp, at two settings of the physics weights.

Six runs: three temporal-exclusion conditions (all snapshots, t=0 dropped, t=0 and
t=0.4 dropped) crossed with ``w_pde = w_bc = w_ic`` at 1.0 and at 1e-4. The data
weight stays at 1.0 throughout, so the pair inside each condition differs only in
how hard the residuals pull.

The solver's own peak is drawn alongside. It exists at eight snapshots; the models
are continuous in time and are queried on a 0.02 s grid, which is what makes the
overshoot between snapshots visible at all.

Run it from anywhere::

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


def _repo() -> Path:
    """Walk up until the directory holding ``share/`` turns up."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "share" / "registry.py").is_file():
            return candidate
    raise SystemExit("cannot locate the repository root from this script's path")


REPO = _repo()
sys.path.insert(0, str(REPO))

from share.checkpoints import resolve_device  # noqa: E402
from share.grid import load_run  # noqa: E402
from share.metrics import score  # noqa: E402
from share.registry import build_agent  # noqa: E402

AMBIENT = 298.0

MODEL = "cpimlp"
POWER = 175.0
ARCHIVE = REPO / "archive"
OUT = Path(__file__).resolve().parent

# 0.02 s is fine enough to catch the between-snapshot peak the solver never reports.
QUERY_TIMES = np.round(np.arange(0.0, 2.8 + 1e-9, 0.02), 3)

STEM = "100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60"

# (key, title, entry at w=1.0, entry at w=1e-4)
CONDITIONS = [
    (
        "included",
        "all snapshots",
        f"20260728-165207_cpimlp_{STEM}",
        f"20260729-152952_cpimlp_{STEM}-phys1e-4",
    ),
    (
        "no_t0",
        "t=0 excluded",
        f"20260728-170003_cpimlp_{STEM}-no-t0",
        f"20260729-152952_cpimlp_{STEM}-no-t0-phys1e-4",
    ),
    (
        "no_t0_t04",
        "t=0, t=0.4 excluded",
        f"20260728-170759_cpimlp_{STEM}-no-t0-t0p4",
        f"20260729-152952_cpimlp_{STEM}-no-t0-t0p4-phys1e-4",
    ),
]

BASELINE = "w = 1.0"
ABLATED = "w = 1e-4"
COLOURS = {BASELINE: "#1f77b4", ABLATED: "#d62728"}


def peak_curve(entry: Path, device) -> np.ndarray:
    """The model's hottest node at each query time, in Kelvin."""
    agent = build_agent(MODEL, entry / "checkpoint.pt", device=device)
    query = [[float(t), POWER] for t in QUERY_TIMES]
    volumes = agent.predict_of(query)  # [B, 1, D, H, W] in Kelvin
    return volumes.amax(dim=(1, 2, 3, 4)).cpu().numpy()


def solver_peak(run) -> np.ndarray:
    """The solver's hottest node at each of its eight snapshots, in Kelvin."""
    truth = run.dT(run.index_of(POWER))  # (nt, nx, ny, nz), T - T_amb
    return truth.reshape(truth.shape[0], -1).max(axis=1) + AMBIENT


def harness_score(entry: Path, run, device) -> dict:
    """``share.metrics.score`` on the eight snapshots, as the training harness ran it.

    Note this is a different question from the curves above. ``score`` compares
    ``dT`` snapshot by snapshot and reports the *worst* relative peak error; the
    curves are absolute temperature sampled far more finely than the solver ever
    reports. A model can look fine here and still overshoot between snapshots.
    """
    config = json.loads((entry / "config.json").read_text())
    agent = build_agent(MODEL, entry / "checkpoint.pt", device=device)
    volume = agent.predict_of([[float(t), POWER] for t in run.t])[:, 0]  # (nt,nz,ny,nx)
    mine = volume.permute(0, 3, 2, 1).cpu().numpy() - AMBIENT  # harness's own order
    return score(
        mine,
        run.dT(run.index_of(POWER)),
        exclude_t0=bool(config.get("exclude_t0", False)),
        exclude_first_snapshots=int(config.get("exclude_first_snapshots", 0)),
    )


def main() -> None:
    device = resolve_device(None)
    run = load_run(REPO / "data" / "torch_20260710-122446_100_250_0.25")
    truth = solver_peak(run)
    print(f"[solver] peak {truth.min():.1f} .. {truth.max():.1f} K over {len(run.t)} snapshots")

    curves: dict[str, dict[str, np.ndarray]] = {}
    for key, title, baseline_name, ablated_name in CONDITIONS:
        curves[key] = {}
        for label, name in ((BASELINE, baseline_name), (ABLATED, ablated_name)):
            entry = ARCHIVE / name
            if not (entry / "checkpoint.pt").is_file():
                raise SystemExit(f"missing checkpoint: {entry}")
            curves[key][label] = peak_curve(entry, device)
            print(f"[{key:>10}] {label:<9} max {curves[key][label].max():8.1f} K  ({name})")

    # ---- figure: one panel per condition, full time range --------------------
    _draw(curves, truth, run, OUT / "peak-temperature-vs-time.png", zoom=None)
    _draw(curves, truth, run, OUT / "peak-temperature-vs-time-zoom.png", zoom=(0.0, 0.4))

    # ---- csv ----------------------------------------------------------------
    columns = ["t_s", "simulation_data_k"]
    for key, _title, _b, _a in CONDITIONS:
        columns += [f"{key}_w1_k", f"{key}_w1e4_k"]

    snapshot_at = {round(float(t), 3): value for t, value in zip(run.t, truth)}
    with open(OUT / "peak-temperature-vs-time.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index, t in enumerate(QUERY_TIMES):
            row = [f"{t:.2f}", ""]
            if round(float(t), 3) in snapshot_at:
                row[1] = f"{snapshot_at[round(float(t), 3)]:.6f}"
            for key, _title, _b, _a in CONDITIONS:
                row.append(f"{curves[key][BASELINE][index]:.6f}")
                row.append(f"{curves[key][ABLATED][index]:.6f}")
            writer.writerow(row)

    # ---- json ---------------------------------------------------------------
    payload = {
        "power_w": POWER,
        "model": MODEL,
        "model_query_times_s": [float(t) for t in QUERY_TIMES],
        "simulation_data_times_s": [float(t) for t in run.t],
        "simulation_data_k": [float(v) for v in truth],
        "weights": {
            BASELINE: "w_data=1.0, w_pde=w_bc=w_ic=1.0",
            ABLATED: "w_data=1.0, w_pde=w_bc=w_ic=1e-4",
        },
        "entries": {
            key: {BASELINE: baseline, ABLATED: ablated}
            for key, _title, baseline, ablated in CONDITIONS
        },
        "models_k": {
            key: {label: [float(v) for v in series] for label, series in by_label.items()}
            for key, by_label in curves.items()
        },
    }
    (OUT / "peak-temperature-vs-time.json").write_text(json.dumps(payload, indent=2))

    # ---- the numbers the README quotes --------------------------------------
    # Recomputed here rather than copied out of metrics.json, so the table in the
    # README is checked against the archive rather than trusting it.
    print("\n=== share.metrics.score at the eight snapshots ===")
    print(f"{'condition':<22} {'weights':<8} {'RMSE':>8} {'Linf':>8} {'peak %':>9}   vs metrics.json")
    for key, title, baseline_name, ablated_name in CONDITIONS:
        for label, name in ((BASELINE, baseline_name), (ABLATED, ablated_name)):
            entry = ARCHIVE / name
            fresh = harness_score(entry, run, device)
            recorded = json.loads((entry / "metrics.json").read_text())["train_power_score"]
            agrees = all(abs(fresh[k] - recorded[k]) < 5e-3 for k in ("rmse", "linf", "peak"))
            note = "matches" if agrees else f"DIFFERS -> {recorded}"
            print(f"{title:<22} {label:<8} {fresh['rmse']:>8.3f} {fresh['linf']:>8.1f} "
                  f"{fresh['peak']:>9.2f}   {note}")

    # What the snapshots cannot show: where the continuous curve actually tops out.
    print("\n=== peak of the continuous curve (0.02 s grid) ===")
    for key, title, _b, _a in CONDITIONS:
        for label in (BASELINE, ABLATED):
            series = curves[key][label]
            top, when = series.max(), QUERY_TIMES[int(np.argmax(series))]
            print(f"{title:<22} {label:<8} {top:8.1f} K at t = {when:.2f} s"
                  f"   (solver tops out at {truth.max():.1f} K)")

    print(f"\n[written] {OUT}")


def _draw(curves, truth, run, path: Path, zoom) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for axis, (key, title, _b, _a) in zip(axes, CONDITIONS):
        for label in (BASELINE, ABLATED):
            axis.plot(QUERY_TIMES, curves[key][label], color=COLOURS[label],
                      linewidth=1.8, label=label, zorder=3)
        axis.plot(run.t, truth, "o", color="black", markersize=6,
                  label="solver", zorder=4)
        axis.plot(run.t, truth, "-", color="black", linewidth=1.0,
                  alpha=0.35, zorder=2)
        axis.set_title(title)
        axis.set_xlabel("time (s)")
        axis.grid(alpha=0.25)
        if zoom is not None:
            axis.set_xlim(*zoom)
    axes[0].set_ylabel("peak temperature (K)")
    axes[0].legend(loc="lower right", framealpha=0.95)

    span = "" if zoom is None else f"  [{zoom[0]}-{zoom[1]} s]"
    fig.suptitle(
        f"cpimlp peak temperature at {POWER:.0f} W -- physics weights 1.0 vs 1e-4{span}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[figure] {path.name}")


if __name__ == "__main__":
    main()
