# Is the ambient y padding earning its place?

For cpimlp, no. Without the padding it lands its worst-case peak at -30.47%, -13.50% and
-18.04% across the three snapshot conditions; with it, the same three read -33.68%,
-33.44% and -14.67%. The middle column is the damage: padding costs cpimlp 20 points of
peak error on the condition that was its best without it. cmlp and cgmlp are closer to a
wash, trading a better peak in one condition for a worse one in another.

The curves say why the padded cpimlp does not simply sit lower. Unpadded, all three of its
conditions top out well *below* the solver — 1528.1, 1515.6 and 1449.3 K against 1651.3 K
— and they reach that maximum at the very end of the run. Padded, the same three reach
1644.1, 1792.8 and 1558.0 K. The padding does lift the pool; it lifts it at the wrong
times, which the snapshot score then charges for.

| Model | Snapshots | curve max (K) | at t (s) | value at t=0 (K) | peak score (%) |
|---|---|---|---|---|---|
| cmlp | all | 1733.4 | 0.58 | 459.4 | -10.20 |
| cmlp | `t=0` excluded | 1624.9 | 2.32 | 1470.8 | -7.60 |
| cmlp | `t=0`, `t=0.4` excluded | 1668.4 | 2.80 | 1414.8 | -5.98 |
| cgmlp | all | 1718.7 | 0.60 | 411.4 | +3.67 |
| cgmlp | `t=0` excluded | 1729.0 | 2.80 | 1587.4 | +5.74 |
| cgmlp | `t=0`, `t=0.4` excluded | 1690.5 | 2.52 | 1390.2 | +2.50 |
| cpimlp | all | 1528.1 | 2.80 | 489.1 | -30.47 |
| cpimlp | `t=0` excluded | 1515.6 | 2.80 | 530.1 | -13.50 |
| cpimlp | `t=0`, `t=0.4` excluded | 1449.3 | 2.18 | 454.7 | -18.04 |

Solver: 298.0 K at `t = 0`, 1645.6 K by `t = 0.4 s`, topping out at 1651.3 K.

The `t = 0` column behaves the same way it does with padding, and for the same reason:
once the first snapshot is unlabelled, cmlp and cgmlp drift to 1400-1590 K there while
cpimlp stays near 500 K. Nothing but the initial-condition residual is holding that region
down, so only the model that has one keeps it.

Read alongside `reports/20260728-1734_c-seed42-pady60-peak-temperature`, which is the same
nine conditions with `--ambient-pad-y-to-index 60`. The two share their query grid and
column names, so the CSVs can be diffed directly.

## Sources

Seed 42, L-BFGS, 1000 iterations, 64x3 hidden, **no** ambient `y` padding.

| Snapshots | cmlp | cgmlp | cpimlp |
|---|---|---|---|
| all | `20260728-141819` | `20260728-142055` | `20260728-142334` |
| `t=0` excluded | `20260728-143223` | `20260728-143446` | `20260728-143721` |
| `t=0`, `t=0.4` excluded | `20260728-145626` | `20260728-145858` | `20260728-150135` |

Each is `archive/<stamp>_<model>_100_250_0.25-lbfgs-small64x3-175w-noval-seed42` with
`-no-t0` or `-no-t0-t0p4` appended for the lower two rows.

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

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42

adding `--exclude-t0` or `--exclude-first-snapshots 2` for the other two conditions, and
the same for `cmlp` and `cgmlp`. **The script that drew these figures was not kept**; see
the reproduce section of the padded companion report for the few lines that rebuild a
curve, or point
`reports/20260729-1545_cpimlp-physics-weight-ablation/make-figures.py` at these entries.
