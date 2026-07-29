# With the ambient y padding in place, which early snapshots should be dropped?

Excluding both `t = 0` and `t = 0.4` is the best of the three for every model, and for
cpimlp it is the only one that helps at all: its peak error sits at -33.68% with all
snapshots and -33.44% with `t = 0` dropped — no change worth the name — and only falls to
-14.67% once `t = 0.4` goes too. cmlp and cgmlp improve more gradually and mostly on Linf,
where cmlp drops from 449.5 K to 105.7 K.

The `t = 0` row is where the padding shows its cost. Including every snapshot leaves cmlp
and cgmlp *overshooting* — peak errors of +7.58% and +3.59%, positive where they were
negative without the padding — because 4.5 million ambient-labelled rows now dominate the
early field and the fit pulls the pool up to compensate elsewhere. Dropping the first
snapshot removes that pull and both go negative again.

| Model | Snapshots | RMSE (K) | Linf (K) | peak (%) |
|---|---|---|---|---|
| cmlp | all | 3.831 | 449.5 | +7.58 |
| cmlp | `t=0` excluded | 2.803 | 93.5 | -4.82 |
| cmlp | `t=0`, `t=0.4` excluded | 2.347 | 105.7 | **-6.38** |
| cgmlp | all | 2.825 | 198.3 | +3.59 |
| cgmlp | `t=0` excluded | 2.949 | 135.5 | -6.26 |
| cgmlp | `t=0`, `t=0.4` excluded | 2.807 | 157.8 | -6.67 |
| cpimlp | all | 7.154 | 484.1 | -33.68 |
| cpimlp | `t=0` excluded | 7.195 | 463.2 | -33.44 |
| cpimlp | `t=0`, `t=0.4` excluded | 5.393 | 201.0 | **-14.67** |

Scored at 175 W by `share.metrics.score`, read from each entry's `metrics.json`. Each run
is scored on the snapshots it was trained on, so the rows within a model are not three
readings of one field.

The figures are the two `share.plotting.scanline` cuts at `t = 0.8, 1.6, 2.8 s`, with the
three conditions side by side. `reports/20260728-1734_c-seed42-pady60-peak-temperature`
tracks the same nine runs through time instead of space, and
`reports/20260729-1545_cpimlp-physics-weight-ablation` asks what happens to the cpimlp
column when the physics weights are weakened.

## Sources

Seed 42, L-BFGS, 1000 iterations, 64x3 hidden, labelled `y` grid padded to index 60 with
ambient-temperature rows (`--ambient-pad-y-to-index 60`).

| Figure | Snapshots | Archive entry |
|---|---|---|
| `cmlp-scanline-comparison.png` | all | `archive/20260728-163931_cmlp_100_250_0.25-lbfgs-small64x3-175w-noval-seed42-pady60` |
| | `t=0` excluded | `archive/20260728-164136_cmlp_...-seed42-pady60-no-t0` |
| | `t=0`, `t=0.4` excluded | `archive/20260728-164339_cmlp_...-seed42-pady60-no-t0-t0p4` |
| `cgmlp-scanline-comparison.png` | all | `archive/20260728-164540_cgmlp_...-seed42-pady60` |
| | `t=0` excluded | `archive/20260728-164753_cgmlp_...-seed42-pady60-no-t0` |
| | `t=0`, `t=0.4` excluded | `archive/20260728-164958_cgmlp_...-seed42-pady60-no-t0-t0p4` |
| `cpimlp-scanline-comparison.png` | all | `archive/20260728-165207_cpimlp_...-seed42-pady60` |
| | `t=0` excluded | `archive/20260728-170003_cpimlp_...-seed42-pady60-no-t0` |
| | `t=0`, `t=0.4` excluded | `archive/20260728-170759_cpimlp_...-seed42-pady60-no-t0-t0p4` |

The elided middle of each name is `100_250_0.25-lbfgs-small64x3-175w-noval`. This README
was written after the fact, from the figures and the archive; the panel titles name the
seed, the optimiser and the padding range, which fixes the batch, and the timestamps
within it are the only nine `pady60` entries.

## How to reproduce

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --ambient-pad-y-to-index 60 \
      --no-progress --tag lbfgs-small64x3-175w-noval-seed42-pady60

adding `--exclude-t0` or `--exclude-first-snapshots 2` for the other two conditions, and
the same for `cmlp` and `cgmlp`. **The script that composed the side-by-side figures was
not kept.** Each third is the standard scanline view:

    python visualize.py cpimlp --entry archive/<entry> --times 0.8 1.6 2.8
