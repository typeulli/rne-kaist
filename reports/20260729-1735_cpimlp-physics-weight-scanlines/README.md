# Where does cpimlp's melt pool go wrong — height, width, or position?

Height, and almost nothing else. Across every snapshot and both weight settings the
profiles sit on top of the solver's on both flanks and reach their maximum at the right
place; what differs is how far up they go. The pool is not smeared or displaced, it is
squashed, so the single peak number the scores report is a fair summary of the failure
rather than an artefact of averaging.

Which setting squashes it depends on *when*. At `t = 0.4 s` the `w = 1.0` runs are far
worse — 893.7 K against the solver's 1347.6 K, a 34% shortfall — and dropping the physics
weights to 1e-4 recovers most of it (1116.2 K, -17%). By `t = 2.8 s` the ordering has
reversed: `w = 1.0` lands within 6-7% while `w = 1e-4` has fallen to -16% or -17%. The
crossover sits near `t = 1.6 s`, where the two settings are within a few percent of each
other and of the solver.

That reversal is the same one the peak-temperature curves in
`20260729-1545_cpimlp-physics-weight-ablation` showed from the other side: the `1e-4`
runs rise quickly and then sag, the `1.0` runs climb slowly and arrive late. The scanlines
say the sag and the climb are both changes in pool height alone.

Two smaller things the cuts make visible. The `t=0` excluded run at `w = 1.0` *overshoots*
at `t = 2.8 s` — 1493.7 K along the scan line, 10.4% above the solver — so its -33.44%
score comes entirely from the early snapshots and the late field is hot, not cold. And the
`1e-4` profiles dip below ambient behind the beam (visible around `x = 25 mm` at
`t = 1.6 s` and `x = 36 mm` at `t = 2.8 s`), which the `1.0` profiles never do. A negative
`dT` is unphysical here; it is the PDE residual going unenforced, and it is the same
weakening that buys the better early peak.

## Comparison

Peak is taken along the scan line; `dT` is temperature rise above the 298 K ambient. RMSE
is over the whole profile, quoted for both cuts as `along / across`. The solver's peak is
1347.6 K at `t = 0.4 s` and 1353.3 K at both later snapshots.

| Condition | t (s) | `w=1.0` peak | err | `w=1e-4` peak | err | `w=1.0` RMSE | `w=1e-4` RMSE |
|---|---|---|---|---|---|---|---|
| all snapshots | 0.4 | 893.7 | **-33.7%** | 1116.2 | **-17.2%** | 96.9 / 161.9 | 45.8 / 100.0 |
| all snapshots | 1.6 | 1211.8 | -10.5% | 1343.4 | **-0.7%** | 27.6 / 55.1 | 41.9 / 28.4 |
| all snapshots | 2.8 | 1269.5 | -6.2% | 1268.2 | -6.3% | 59.4 / 84.8 | 33.3 / 57.5 |
| `t=0` excluded | 0.4 | 896.9 | **-33.4%** | 1175.1 | **-12.8%** | 94.5 / 166.0 | 32.8 / 68.9 |
| `t=0` excluded | 1.6 | 1270.1 | -6.2% | 1351.0 | **-0.2%** | 18.0 / 38.9 | 16.7 / 14.6 |
| `t=0` excluded | 2.8 | 1493.7 | **+10.4%** | 1138.2 | -15.9% | 42.0 / 43.5 | 39.4 / 87.7 |
| `t=0`, `t=0.4` excluded | 0.4 † | 953.5 | -29.2% | 1136.5 | -15.7% | 80.4 / 148.2 | 58.6 / 79.3 |
| `t=0`, `t=0.4` excluded | 1.6 | 1198.2 | -11.5% | 1174.8 | -13.2% | 28.5 / 60.5 | 43.3 / 70.0 |
| `t=0`, `t=0.4` excluded | 2.8 | 1260.0 | **-6.9%** | 1122.6 | -17.1% | 21.6 / 56.4 | 47.1 / 90.9 |

† `t = 0.4 s` is excluded from this condition's training data *and* from its score, so
those two rows are extrapolation, not fit.

**These three snapshots are not the whole score.** `share.metrics.score` reports the worst
relative peak error over every snapshot a run was scored on, which for the eight-snapshot
field can land on a time not shown here — the `t=0, t=0.4 excluded` run at `w = 1.0`
scores -14.67% overall, worse than any of its three rows above, so its worst snapshot is
one of `t = 0.8, 1.2, 2.0, 2.4`. Use the ablation report's table for the headline numbers
and this one for the shape.

## Sources

Every run is cpimlp at 175 W, seed 42, L-BFGS for 1000 iterations, 64x3 hidden, labelled
`y` grid padded to index 60. `w_data = 1.0` throughout; the weights column is
`w_pde = w_bc = w_ic`. Same six entries as
`reports/20260729-1545_cpimlp-physics-weight-ablation`.

| Condition | Weights | Archive entry |
|---|---|---|
| all snapshots | 1.0 | `archive/20260728-165207_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60` |
| all snapshots | 1e-4 | `archive/20260729-152952_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-phys1e-4` |
| `t=0` excluded | 1.0 | `archive/20260728-170003_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0` |
| `t=0` excluded | 1e-4 | `archive/20260729-152952_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-phys1e-4` |
| `t=0`, `t=0.4` excluded | 1.0 | `archive/20260728-170759_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-t0p4` |
| `t=0`, `t=0.4` excluded | 1e-4 | `archive/20260729-152952_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60-no-t0-t0p4-phys1e-4` |

| File | What it holds |
|---|---|
| `scanline-along.png` | the cut down the scan line, `y = 5.0 mm`, one row per snapshot |
| `scanline-across.png` | the cut across the track at the solver's beam position |
| `scanline-comparison.csv` | every row of the table above, both cuts, unrounded |
| `scanline-comparison.json` | the same with the entry names |

Both cuts are on the top surface and are the two `share.plotting.scanline` draws; the
difference is that each panel here carries the solver and both settings rather than one
model at a time. The `x` index of the across-track cut is taken from the solver's peak, so
every curve in a panel is cut at the same place.

## How to reproduce

The six runs are already in `archive/`; the three `1e-4` ones came from

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --ambient-pad-y-to-index 60 \
      --w-pde 1e-4 --w-bc 1e-4 --w-ic 1e-4 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42-pady60-phys1e-4

with `--exclude-t0` and `--exclude-first-snapshots 2` for the other two conditions. Then,
from this directory:

    python make-figures.py

It names the six entries explicitly, so it redraws this report rather than whatever the
newest runs happen to be.
