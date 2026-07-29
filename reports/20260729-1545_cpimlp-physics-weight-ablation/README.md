# Does dropping cpimlp's physics weights to 1e-4 recover the melt pool?

Mostly yes, and for a reason worth knowing: at `w_pde = w_bc = w_ic = 1.0` the residuals
are strong enough to flatten the pool, and backing them off by four orders of magnitude
lets the data pull the peak back up. Worst-case peak error falls from **-33.7% to -17.2%**
with every snapshot in training, and from **-33.4% to -15.9%** with `t=0` held out — where
RMSE also drops by 61%, from 7.195 K to 2.808 K.

The exception is the third condition. With both `t=0` and `t=0.4` excluded, the weaker
weights make things *worse* (-14.67% to -17.05%), and that condition was already the best
of the three at `w = 1.0`. The pattern behind all three is the same: **the physics terms
are only load-bearing where the labels are not.** Drop the labels covering the first
0.4 s and the residuals become the sole source of information about early time; weaken
them too and nothing is left holding that region down.

The zoom figure makes the cost explicit. At `t = 0` the solver is uniformly ambient
(298 K), and the models report:

| condition | `w = 1.0` | `w = 1e-4` |
|---|---|---|
| all snapshots | 654.9 K | 668.1 K |
| `t=0` excluded | 747.5 K | **1205.8 K** |
| `t=0`, `t=0.4` excluded | 723.2 K | **1382.3 K** |

With `t=0` labelled, the two settings agree — the data pins the initial condition and the
IC residual has nothing left to do. Remove that label and the `1e-4` runs drift a further
450–650 K away from ambient, because at 1e-4 the IC term costs almost nothing to violate.
So the improvement in peak temperature is bought by abandoning the initial condition
wherever no label enforces it.

Neither setting reproduces the solver's actual shape. The solver jumps from 298 K to
1645.6 K within the first 0.4 s and is then flat to within 6 K for the remaining 2.4 s;
every model climbs through that interval on a gentle ramp. Snapshots are 0.4 s apart, so
nothing in the training data describes what happens inside the first one, and a smooth
network fills it with a slope. This is a sampling limit, not a weighting one.

One more thing the snapshot scores hide: at `w = 1.0` with `t=0` excluded, the continuous
curve keeps rising past the solver and tops out at **1792.8 K at t = 2.78 s**, 141 K above
anything the solver reaches. Its `peak` score is -33.44%, which reads as a flattened pool —
and it is, at the snapshots. Between them it overshoots instead. The metric samples eight
points; the model is defined everywhere.

## Scores

`share.metrics.score` at the eight snapshots, against the 175 W field. `peak` is the worst
relative error of the melt pool maximum over the snapshots the run was scored on, so lower
magnitude is better. Recomputed from the checkpoints by `make-figures.py` and verified to
match each entry's own `metrics.json`.

| condition | weights | RMSE (K) | Linf (K) | peak (%) |
|---|---|---|---|---|
| all snapshots | 1.0 | 7.154 | 484.1 | -33.68 |
| all snapshots | 1e-4 | **5.136** | **370.1** | **-17.17** |
| `t=0` excluded | 1.0 | 7.195 | 463.2 | -33.44 |
| `t=0` excluded | 1e-4 | **2.808** | **233.7** | **-15.89** |
| `t=0`, `t=0.4` excluded | 1.0 | 5.393 | **201.0** | **-14.67** |
| `t=0`, `t=0.4` excluded | 1e-4 | **4.803** | 267.7 | -17.05 |

**The training losses are not comparable across the two columns and are deliberately left
out.** Lowering three of the four weights by 1e-4 shrinks the total by construction — the
`1e-4` runs report 2.2e-06 to 6.5e-06 against 2.9e-05 — and none of that difference means
the fit improved. Only the scores above compare like with like.

## Sources

Every run is cpimlp at 175 W, seed 42, L-BFGS for 1000 iterations, 64x3 hidden, with the
labelled `y` grid padded to index 60. `w_data = 1.0` throughout; the weights column is
`w_pde = w_bc = w_ic`.

| Condition | Weights | Archive entry |
|---|---|---|
| all snapshots | 1.0 | `archive/20260728-165207_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60` |
| all snapshots | 1e-4 | `archive/20260729-152952_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-phys1e-4` |
| `t=0` excluded | 1.0 | `archive/20260728-170003_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0` |
| `t=0` excluded | 1e-4 | `archive/20260729-152952_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-phys1e-4` |
| `t=0`, `t=0.4` excluded | 1.0 | `archive/20260728-170759_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-t0p4` |
| `t=0`, `t=0.4` excluded | 1e-4 | `archive/20260729-152952_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-t0p4-phys1e-4` |

Both figures, the CSV and the JSON come from all six entries at once via `make-figures.py`,
kept in this directory.

| File | What it holds |
|---|---|
| `peak-temperature-vs-time.png` | the full 2.8 s, one panel per condition |
| `peak-temperature-vs-time-zoom.png` | the same, restricted to the first 0.4 s |
| `peak-temperature-vs-time.csv` | 141 query times x 6 runs, plus the solver's 8 snapshots |
| `peak-temperature-vs-time.json` | the same series with the entry names and weight settings |

## How to reproduce

The three `1e-4` runs. The `1.0` runs are the same three commands with the weight flags
removed, and are already in `archive/` from 2026-07-28.

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --ambient-pad-y-to-index 60 \
      --w-pde 1e-4 --w-bc 1e-4 --w-ic 1e-4 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42-pady60-phys1e-4

    python train.py cpimlp ... --exclude-t0 \
      --tag lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-phys1e-4

    python train.py cpimlp ... --exclude-first-snapshots 2 \
      --tag lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-t0p4-phys1e-4

Then the figures, from this directory:

    python make-figures.py

It reads the six entries by name, so it reproduces this report exactly rather than
whatever the newest runs happen to be.
