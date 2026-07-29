# Does dropping the t=0 snapshot help the control models? (seed 42)

Here it does, and most of the gain is cpimlp's: excluding `t = 0` takes its peak error
from -30.47% to -13.50% and its RMSE from 6.968 to 5.499 K. cmlp improves more modestly
(-10.20% to -7.60%), and cgmlp moves the wrong way on both counts, from +3.67% to +5.74%.

This is the same comparison as `reports/20260728-1410_c-seed0-t0-scanline-comparison`, run
at a different seed, and the two disagree. At seed 0 excluding `t = 0` made cpimlp's peak
error *worse* (-13.62% to -21.57%); at seed 42 it nearly halves it. Neither run is wrong —
they are one sample each of a change whose effect is smaller than the seed-to-seed spread,
which is what the pair together establishes. Any later claim about the `t = 0` snapshot
needs more than one seed behind it.

| Model | | RMSE (K) | Linf (K) | peak (%) |
|---|---|---|---|---|
| cmlp | `t=0` included | 2.590 | 167.6 | -10.20 |
| cmlp | `t=0` excluded | 2.006 | 119.2 | -7.60 |
| cgmlp | `t=0` included | 2.754 | 128.3 | +3.67 |
| cgmlp | `t=0` excluded | 3.094 | 144.3 | +5.74 |
| cpimlp | `t=0` included | 6.968 | 437.1 | -30.47 |
| cpimlp | `t=0` excluded | 5.499 | 255.9 | -13.50 |

Scored at 175 W by `share.metrics.score`, read from each entry's `metrics.json`. The
figures are the two `share.plotting.scanline` cuts at `t = 0.8, 1.6, 2.8 s`, with the
included and excluded runs side by side.

## Sources

Seed 42, L-BFGS, 1000 iterations, 64x3 hidden, no ambient `y` padding.

| Figure | Condition | Archive entry |
|---|---|---|
| `cmlp-scanline-comparison.png` | `t=0` included | `archive/20260728-141819_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42` |
| | `t=0` excluded | `archive/20260728-143223_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0` |
| `cgmlp-scanline-comparison.png` | `t=0` included | `archive/20260728-142055_cgmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42` |
| | `t=0` excluded | `archive/20260728-143446_cgmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0` |
| `cpimlp-scanline-comparison.png` | `t=0` included | `archive/20260728-142334_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42` |
| | `t=0` excluded | `archive/20260728-143721_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0` |

This README was written after the fact, from the figures and the archive. The entries were
identified by recomputing the scanline RMSE at `t = 0.8 s` from each candidate checkpoint
and matching it against the value in the panel titles (43.68 K and 44.52 K for cpimlp).

## How to reproduce

The runs:

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --exclude-t0 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42-no-t0

and the same for `cmlp` and `cgmlp`. **The script that composed the side-by-side figures
was not kept.** Each half is the standard scanline view:

    python visualize.py cpimlp --entry archive/<entry> --times 0.8 1.6 2.8
