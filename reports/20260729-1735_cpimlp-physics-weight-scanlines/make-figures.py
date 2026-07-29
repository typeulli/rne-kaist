"""Surface scanlines for cpimlp at two settings of the physics weights.

The companion report ``20260729-1545_cpimlp-physics-weight-ablation`` tracked one number
per snapshot -- the hottest node. That says the pool is flattened but not how: a peak can
be short because the profile is squashed, or because it is smeared wide, or because it
sits in the wrong place. The cuts here show which.

Both cuts are taken on the top surface, the same two ``share.plotting.scanline`` draws:
along the scan line at the middle of the plate, and across the track at whichever ``x``
the solver's own peak sits at. Unlike that function, each panel carries the solver and
*both* weight settings, since the comparison is between the settings.

Three snapshots: ``t = 0.4`` is the first labelled one for the ``no-t0`` run and the last
excluded one for ``no-t0-t0p4``, so the two conditions disagree there by construction;
``t = 1.6`` and ``t = 2.8`` are steady and near the end.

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
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "share" / "registry.py").is_file():
            return candidate
    raise SystemExit("cannot locate the repository root from this script's path")


REPO = _repo()
sys.path.insert(0, str(REPO))

from share.checkpoints import resolve_device  # noqa: E402
from share.grid import load_run  # noqa: E402
from share.registry import build_agent  # noqa: E402

MODEL = "cpimlp"
POWER = 175.0
AMBIENT = 298.0
ARCHIVE = REPO / "archive"
OUT = Path(__file__).resolve().parent
WANT = [0.4, 1.6, 2.8]

STEM = "100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60"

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
STYLE = {
    BASELINE: dict(color="#1f77b4", linestyle="--", linewidth=1.6),
    ABLATED: dict(color="#d62728", linestyle="--", linewidth=1.6),
}
SOLVER = dict(color="black", linestyle="-", linewidth=2.0)

CUTS = [
    ("along", "along the scan line"),
    ("across", "across the track"),
]


def field(entry: Path, run, device) -> np.ndarray:
    """The model's dT on the solver's own grid, ``(nt, nx, ny, nz)``."""
    agent = build_agent(MODEL, entry / "checkpoint.pt", device=device)
    volume = agent.predict_of([[float(t), POWER] for t in run.t])[:, 0]
    return volume.permute(0, 3, 2, 1).cpu().numpy() - AMBIENT


def cut(dT: np.ndarray, run, snapshot: int, ix: int, iy: int, which: str):
    """One profile on the top surface: ``(axis, values)``."""
    if which == "along":
        return run.x, dT[snapshot, :, iy, -1]
    return run.y, dT[snapshot, ix, :, -1]


def main() -> None:
    device = resolve_device(None)
    run = load_run(REPO / "data" / "torch_20260710-122446_100_250_0.25")
    truth = run.dT(run.index_of(POWER))
    iy = len(run.y) // 2
    rows = [int(np.argmin(np.abs(run.t - w))) for w in WANT]
    print(f"[snapshots] {[float(run.t[j]) for j in rows]} s")

    fields: dict[tuple[str, str], np.ndarray] = {}
    for key, _title, baseline_name, ablated_name in CONDITIONS:
        for label, name in ((BASELINE, baseline_name), (ABLATED, ablated_name)):
            fields[(key, label)] = field(ARCHIVE / name, run, device)
            print(f"[field] {name}")

    # The beam's x index at each snapshot, taken from the solver so every curve is cut
    # at the same place rather than at its own peak.
    beam = {
        j: (int(np.argmax(truth[j, :, iy, -1])) if truth[j].max() > 1 else len(run.x) // 2)
        for j in rows
    }

    for which, cut_title in CUTS:
        _draw(fields, truth, run, rows, beam, iy, which, cut_title,
              OUT / f"scanline-{which}.png")

    # ---- the comparison table ----------------------------------------------
    table = []
    for key, title, _b, _a in CONDITIONS:
        for label in (BASELINE, ABLATED):
            for j in rows:
                for which, _ct in CUTS:
                    axis, tr = cut(truth, run, j, beam[j], iy, which)
                    _axis, pr = cut(fields[(key, label)], run, j, beam[j], iy, which)
                    rmse = float(np.sqrt(((pr - tr) ** 2).mean()))
                    peak_err = float(pr.max() - tr.max())
                    rel = 100.0 * peak_err / tr.max() if tr.max() > 1 else float("nan")
                    table.append({
                        "condition": title, "weights": label,
                        "t_s": float(run.t[j]), "cut": which,
                        "solver_peak_dt_k": float(tr.max()),
                        "model_peak_dt_k": float(pr.max()),
                        "peak_error_k": peak_err, "peak_error_pct": rel,
                        "profile_rmse_k": rmse,
                    })

    with open(OUT / "scanline-comparison.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        for row in table:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                             for k, v in row.items()})

    (OUT / "scanline-comparison.json").write_text(json.dumps({
        "model": MODEL, "power_w": POWER, "snapshots_s": WANT,
        "entries": {key: {BASELINE: b, ABLATED: a}
                    for key, _t, b, a in CONDITIONS},
        "rows": table,
    }, indent=2))

    print(f"\n{'condition':<22} {'w':<8} {'t':>4} {'cut':<7} "
          f"{'peak dT':>9} {'err K':>8} {'err %':>8} {'RMSE':>8}")
    for row in table:
        print(f"{row['condition']:<22} {row['weights']:<8} {row['t_s']:>4.1f} "
              f"{row['cut']:<7} {row['model_peak_dt_k']:>9.1f} {row['peak_error_k']:>8.1f} "
              f"{row['peak_error_pct']:>8.2f} {row['profile_rmse_k']:>8.2f}")

    print(f"\n[written] {OUT}")


def _draw(fields, truth, run, rows, beam, iy, which, cut_title, path: Path) -> None:
    fig, axes = plt.subplots(len(rows), len(CONDITIONS),
                             figsize=(15, 3.4 * len(rows)), squeeze=False, sharey=True)
    for r, j in enumerate(rows):
        axis_values, tr = cut(truth, run, j, beam[j], iy, which)
        for c, (key, title, _b, _a) in enumerate(CONDITIONS):
            panel = axes[r][c]
            panel.plot(axis_values, tr, label="solver", **SOLVER, zorder=4)
            for label in (BASELINE, ABLATED):
                _axis, pr = cut(fields[(key, label)], run, j, beam[j], iy, which)
                rmse = float(np.sqrt(((pr - tr) ** 2).mean()))
                panel.plot(axis_values, pr, label=f"{label}   RMSE {rmse:.1f} K",
                           **STYLE[label], zorder=3)
            panel.grid(alpha=0.25)
            panel.legend(fontsize=8, loc="upper right", framealpha=0.95)
            if r == 0:
                panel.set_title(title, fontsize=11)
            if c == 0:
                panel.set_ylabel(f"t = {run.t[j]:.1f} s\ndT [K]")
            if r == len(rows) - 1:
                panel.set_xlabel("x [mm]" if which == "along" else "y [mm]")

    where = (f"y = {run.y[iy]:.1f} mm" if which == "along"
             else f"x = {run.x[beam[rows[0]]]:.2f} mm at t = {run.t[rows[0]]:.1f} s")
    fig.suptitle(
        f"cpimlp surface scanline, {cut_title} ({where}) -- {POWER:.0f} W, "
        f"physics weights 1.0 vs 1e-4",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[figure] {path.name}")


if __name__ == "__main__":
    main()
