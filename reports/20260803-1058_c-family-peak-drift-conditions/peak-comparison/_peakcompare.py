"""The peak-temperature panel alone, with all three controls on one axis.

Each run's own scan line answers "does this model's peak track the solver's". Put
the three on one axis and it answers the question the report actually turns on:
whether a condition does the same thing to all three, or whether what looks like a
condition is one model's seed noise.

The numbers are parsed out of the training logs rather than recomputed -- that
history block is what ``share/scanline.py`` printed while it drew each figure, so
these curves are the same curves, not a second opinion about them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, r"D:\School\Ksa\Rne\rne-kaist")
sys.path.insert(0, r"D:\Bufs\Claude Files\2026-08-03")

from share import caption  # noqa: E402
from trend import LOGS, excluded_steps, trace  # noqa: E402

REPO = Path(r"D:\School\Ksa\Rne\rne-kaist")
STEP = 0.4
SOLVER_COLOUR = "#2a78d6"

# The same window as the per-model scan lines, so the six overlays and the
# eighteen individual figures can all be read against each other. The measured
# range over every run's trained, heated steps is 1551.9 .. 1710.1 K.
PEAK_YLIM = (1540.0, 1720.0)

# Okabe-Ito, and a line style each so colour is never the only cue.
# The last field staggers the value labels sideways, so three models that agree at
# one time step do not write their numbers on top of each other.
MODELS = (
    ("cmlp", "#eb6834", "--", "o", -18),
    ("cgmlp", "#009e73", "-.", "s", 0),
    ("cpimlp", "#cc79a7", ":", "^", 18),
)

# What the three runs of a condition genuinely share. cpimlp counts its budget in
# iterations and carries physics weights, so quoting its whole config as the
# condition's would be quoting one model's settings as all three.
SHARED_KEYS = (
    "seed", "exclude", "pad_y_to_index", "hidden", "activation", "optimizer",
    "lr", "val_fraction", "tag",
)


def draw(condition: str, entries: dict[str, str], out: Path) -> None:
    figure, axis = plt.subplots(figsize=(13, 6.2), layout="constrained")
    dropped = excluded_steps(condition)
    trained_from = dropped * STEP if dropped else None

    solver_drawn = False
    lows, highs = [], []
    for model, colour, style, marker, _ in MODELS:
        rows = trace(LOGS / f"{model}_{condition}.log")
        if not rows:
            print(f"  !! no history for {model} {condition}")
            continue
        times = [r[0] for r in rows]
        truth = [r[1] for r in rows]
        mine = [r[2] for r in rows]

        if not solver_drawn:  # identical for all three: same run, same power
            axis.plot(times, truth, color=SOLVER_COLOUR, linewidth=2.4,
                      marker="D", markersize=5, label="simulation", zorder=3)
            solver_drawn = True
            heated = [(t, v) for t, v in zip(times, truth) if v > 348.0]
            lows += [v for _, v in heated]
            highs += [v for _, v in heated]

        axis.plot(times, mine, color=colour, linewidth=1.8, linestyle=style,
                  marker=marker, markersize=4.5, label=model)
        for t, reference, value in zip(times, truth, mine):
            if trained_from is not None and t < trained_from - 1e-9:
                continue  # extrapolation; kept off the limits, as in the scan lines
            if reference < 348.0:
                continue  # the cold start -- judged by the solver, not by the model,
                # which predicts 354 K at t = 0 and would clear a threshold on itself
            lows.append(value)
            highs.append(value)

    low, high = PEAK_YLIM
    pad = 0.0
    axis.set_ylim(low, high)

    # Values at every marker, staggered by curve so four series can share a point in
    # time without writing over each other.
    for model, colour, _style, _marker, shift in MODELS:
        rows = trace(LOGS / f"{model}_{condition}.log")
        for time, _truth, mine, _delta in rows:
            if not (low - pad <= mine <= high + pad):
                continue
            axis.annotate(f"{mine:.0f}", (time, mine), textcoords="offset points",
                          xytext=(shift, 8), ha="center", fontsize=6.5, color=colour)
    rows = trace(LOGS / f"cmlp_{condition}.log")
    for time, truth, *_ in rows:
        if low - pad <= truth <= high + pad:
            axis.annotate(f"{truth:.0f}", (time, truth), textcoords="offset points",
                          xytext=(0, -14), ha="center", fontsize=6.5, color=SOLVER_COLOUR)

    if trained_from is not None:
        axis.axvspan(-0.05, trained_from, color="#52514e", alpha=0.10,
                     zorder=0, linewidth=0)
        axis.text(0.0, high + pad * 0.9, "excluded from training",
                  fontsize=8, color="#52514e", va="top", ha="left")

    axis.set_xlabel("t [s]")
    axis.set_ylabel("peak T on the plane [K]")
    axis.set_title("top surface: peak temperature over the whole plane, all three controls",
                   fontsize=11)
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=9, ncol=4, loc="upper center",
                bbox_to_anchor=(0.5, -0.10))

    config = json.loads(
        (REPO / "archive" / entries["cmlp"] / "config.json").read_text(encoding="utf-8")
    )
    caption.stamp(
        figure,
        "cmlp  ·  cgmlp  ·  cpimlp",
        {key: config.get(key) for key in SHARED_KEYS},
        subject="P = 175 W   top surface",
    )
    figure.savefig(out, dpi=150)
    plt.close(figure)
    print(f"  {out.name}")


def main(report: Path) -> None:
    scores = json.loads((report / "_scores.json").read_text(encoding="utf-8"))
    by_condition: dict[str, dict[str, str]] = {}
    for row in scores:
        by_condition.setdefault(row["condition"], {})[row["model"]] = row["entry"]

    out = report / "peak-comparison"
    out.mkdir(exist_ok=True)
    for condition, entries in by_condition.items():
        draw(condition, entries, out / f"peak_{condition}.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
