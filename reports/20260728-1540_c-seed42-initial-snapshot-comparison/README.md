# If dropping t=0 helps, does dropping t=0.4 as well help more?

Only for the two data-driven models. Going from "`t = 0` excluded" to "`t = 0` and
`t = 0.4` excluded" improves cmlp (peak -7.60% to -5.98%) and cgmlp (+5.74% to +2.50%),
and both get better on RMSE and Linf at the same time. cpimlp goes the other way on every
count, worst on peak: -13.50% to -18.04%.

The split follows what each model has left to learn from. cmlp and cgmlp fit labels only,
so removing the two snapshots where the field changes fastest removes the part they fit
worst, and the remaining fit tightens. cpimlp also carries residuals, and the initial
condition it is asked to satisfy lives exactly at the `t = 0` end that has now been
stripped of labels twice over — the physics is pulling towards an initial state no label
corroborates.

| Model | | RMSE (K) | Linf (K) | peak (%) |
|---|---|---|---|---|
| cmlp | `t=0` only | 2.006 | 119.2 | -7.60 |
| cmlp | `t=0` and `t=0.4` | 1.718 | 107.3 | **-5.98** |
| cgmlp | `t=0` only | 3.094 | 144.3 | +5.74 |
| cgmlp | `t=0` and `t=0.4` | 2.080 | 99.1 | **+2.50** |
| cpimlp | `t=0` only | 5.499 | 255.9 | **-13.50** |
| cpimlp | `t=0` and `t=0.4` | 6.502 | 308.5 | -18.04 |

Scored at 175 W by `share.metrics.score`, read from each entry's `metrics.json`. Note the
two columns are scored on different snapshot sets — each run is scored on what it was
trained on — so the comparison is between two models' best cases, not two numbers over one
field.

## Sources

Seed 42, L-BFGS, 1000 iterations, 64x3 hidden, no ambient `y` padding. The left column
here is the same set of runs as the right column of
`reports/20260728-1446_c-seed42-t0-scanline-comparison`.

| Figure | Condition | Archive entry |
|---|---|---|
| `cmlp-scanline-comparison.png` | `t=0` only | `archive/20260728-143223_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0` |
| | `t=0` and `t=0.4` | `archive/20260728-145626_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0-t0p4` |
| `cgmlp-scanline-comparison.png` | `t=0` only | `archive/20260728-143446_cgmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0` |
| | `t=0` and `t=0.4` | `archive/20260728-145858_cgmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0-t0p4` |
| `cpimlp-scanline-comparison.png` | `t=0` only | `archive/20260728-143721_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0` |
| | `t=0` and `t=0.4` | `archive/20260728-150135_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-no-t0-t0p4` |

This README was written after the fact, from the figures and the archive. The entries were
identified by recomputing the scanline RMSE at `t = 0.8 s` from each candidate checkpoint
and matching it against the value in the panel titles (44.52 K and 55.27 K for cpimlp).

## How to reproduce

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --exclude-t0 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42-no-t0

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --exclude-first-snapshots 2 \
      --no-progress --tag lbfgs-small64x3-175w-noval-seed42-no-t0-t0p4

and the same for `cmlp` and `cgmlp`. **The script that composed the side-by-side figures
was not kept.** Each half is the standard scanline view:

    python visualize.py cpimlp --entry archive/<entry> --times 0.8 1.6 2.8
