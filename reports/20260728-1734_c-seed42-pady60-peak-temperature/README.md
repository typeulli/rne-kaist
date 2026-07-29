# What do the padded models do between the snapshots?

They are not defined only at the eight times the solver reports, and querying them on a
0.02 s grid finds behaviour the scores cannot see. Every model overshoots somewhere:
cmlp reaches 1772.8 K at `t = 0.62 s` with all snapshots trained on, cgmlp 1743.4 K at
`t = 0.54 s`, and cpimlp 1792.8 K at `t = 2.78 s` with `t = 0` excluded — against a solver
that never exceeds 1651.3 K. The last of those carries a peak score of -33.44%, which
reads as a flattened pool; at the snapshots it is flattened, and between them it is 141 K
too hot.

The `t = 0` column is the sharper finding. The solver is uniformly ambient there, 298 K.
With the first snapshot excluded, cmlp reports **1528.1 K** and cgmlp **1445.6 K** — they
have no reason not to, since nothing labels that region and neither model carries any
physics. cpimlp reports 747.5 K under the same exclusion, and the difference is its
initial-condition residual, which holds the early field down where labels no longer do.
This is the one place in these three models where the PINN formulation clearly earns its
cost.

| Model | Snapshots | curve max (K) | at t (s) | value at t=0 (K) |
|---|---|---|---|---|
| cmlp | all | 1772.8 | 0.62 | 747.5 |
| cmlp | `t=0` excluded | 1648.9 | 2.22 | **1528.1** |
| cmlp | `t=0`, `t=0.4` excluded | 1664.8 | 2.34 | **1540.6** |
| cgmlp | all | 1743.4 | 0.54 | 496.3 |
| cgmlp | `t=0` excluded | 1685.1 | 2.22 | **1445.6** |
| cgmlp | `t=0`, `t=0.4` excluded | 1649.1 | 1.82 | **1529.9** |
| cpimlp | all | 1644.1 | 2.36 | 654.9 |
| cpimlp | `t=0` excluded | 1792.8 | 2.78 | 747.5 |
| cpimlp | `t=0`, `t=0.4` excluded | 1558.0 | 2.80 | 723.2 |

Solver: 298.0 K at `t = 0`, rising to 1645.6 K by `t = 0.4 s` and flat to within 6 K
thereafter, topping out at 1651.3 K. No model reproduces that step — the snapshots are
0.4 s apart, so nothing in the training data describes the interior of the first one, and
every curve crosses it on a ramp.

`reports/20260728-1747_c-seed42-no-padding-peak-temperature` is the same nine conditions
without the ambient `y` padding, and `reports/20260728-1727_c-seed42-pady60-time-comparison`
is these same nine runs cut through space instead of time.

## Sources

Seed 42, L-BFGS, 1000 iterations, 64x3 hidden, labelled `y` grid padded to index 60. All
four output files come from the nine entries at once.

| Snapshots | cmlp | cgmlp | cpimlp |
|---|---|---|---|
| all | `20260728-163931` | `20260728-164540` | `20260728-165207` |
| `t=0` excluded | `20260728-164136` | `20260728-164753` | `20260728-170003` |
| `t=0`, `t=0.4` excluded | `20260728-164339` | `20260728-164958` | `20260728-170759` |

Each is `archive/<stamp>_<model>_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60`
with `-no-t0` or `-no-t0-t0p4` appended for the lower two rows.

This README was written after the fact. The mapping was confirmed by rebuilding each
checkpoint's peak curve on the same 0.02 s grid and matching it against `models_k` in
`peak-temperature-vs-time.json`, which agrees to 0.0 K.

| File | What it holds |
|---|---|
| `peak-temperature-vs-time.png` | the nine curves against the solver's eight snapshots |
| `peak-temperature-vs-time-zoom.png` | the same, restricted to the early rise |
| `peak-temperature-vs-time.csv` | 141 query times x 9 runs, plus the solver column |
| `peak-temperature-vs-time.json` | the same series, keyed by model and condition |

## How to reproduce

The runs are as in `reports/20260728-1727_c-seed42-pady60-time-comparison`. **The script
that drew these figures was not kept**, but the curve is short to rebuild: for each entry,

    from share.registry import build_agent
    agent = build_agent(model, entry / "checkpoint.pt")
    peak = agent.predict_of([[t, 175.0] for t in times]).amax(dim=(1, 2, 3, 4))

with `times = arange(0, 2.8, 0.02)`. `reports/20260729-1545_cpimlp-physics-weight-ablation/make-figures.py`
does exactly this for six cpimlp entries and can be pointed at these nine.
