# Does dropping the t=0 snapshot help the control models? (seed 0)

Not clearly, and not in the same direction for all three. Excluding the uniformly ambient
`t = 0` snapshot from the labelled data leaves cmlp worse on RMSE (1.368 to 2.695 K) and
barely moved on peak, pushes cgmlp's peak from -2.90% to +3.17% — through zero rather than
towards it — and improves cpimlp's RMSE while making its peak error half again as bad
(-13.62% to -21.57%). Nothing here says the snapshot was hurting.

The companion run at seed 42 (`reports/20260728-1446_c-seed42-t0-scanline-comparison`)
disagrees, most sharply on cpimlp, where excluding `t = 0` *halves* the peak error instead
of worsening it. Two seeds pointing opposite ways on the same change is the finding: at
this model size the effect of the snapshot is smaller than the spread between seeds.

| Model | | RMSE (K) | Linf (K) | peak (%) |
|---|---|---|---|---|
| cmlp | `t=0` included | 1.368 | 113.1 | -7.45 |
| cmlp | `t=0` excluded | 2.695 | 152.3 | -7.00 |
| cgmlp | `t=0` included | 2.044 | 110.8 | -2.90 |
| cgmlp | `t=0` excluded | 2.205 | 123.0 | +3.17 |
| cpimlp | `t=0` included | 6.075 | 628.3 | -13.62 |
| cpimlp | `t=0` excluded | 5.503 | 322.0 | -21.57 |

Scored at 175 W by `share.metrics.score`, read from each entry's `metrics.json`. The
figures are the two `share.plotting.scanline` cuts at `t = 0.8, 1.6, 2.8 s`, with the
included and excluded runs side by side.

## Sources

Seed 0 (the parser default, which is why no `seed` appears in the tags), L-BFGS, 1000
iterations, 64x3 hidden, no ambient `y` padding.

| Figure | Condition | Archive entry |
|---|---|---|
| `cmlp-scanline-comparison.png` | `t=0` included | `archive/20260727-161844_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval` |
| | `t=0` excluded | `archive/20260728-131418_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed0-no-t0` |
| `cgmlp-scanline-comparison.png` | `t=0` included | `archive/20260727-161844_cgmlp_100_250_0.25-lbfgs-small64x3-175w-noval` |
| | `t=0` excluded | `archive/20260728-131627_cgmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed0-no-t0` |
| `cpimlp-scanline-comparison.png` | `t=0` included | `archive/20260727-161844_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval` |
| | `t=0` excluded | `archive/20260728-131855_cpimlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed0-no-t0` |

This README was written after the fact, from the figures and the archive. The entries were
identified by recomputing the scanline RMSE at `t = 0.8 s` from each candidate checkpoint
and matching it against the value printed in the panel titles (43.26 K and 37.58 K for
cpimlp), so the mapping above is checked rather than assumed.

## How to reproduce

The runs:

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --no-progress \
      --tag lbfgs-small64x3-175w-noval

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 0 --exclude-t0 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed0-no-t0

and the same for `cmlp` and `cgmlp`. **The script that composed the side-by-side figures
was not kept.** Each half is the standard scanline view, so the panels can be redrawn one
entry at a time with

    python visualize.py cpimlp --entry archive/<entry> --times 0.8 1.6 2.8

which writes `figures/scanline.png` into the entry; the report figure is two of those
placed next to each other.
