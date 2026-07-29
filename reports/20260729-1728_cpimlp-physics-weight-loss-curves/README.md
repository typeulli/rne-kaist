# What does cpimlp actually give up when the physics weights drop to 1e-4?

The heat equation, by two to three orders of magnitude. Weakening `w_pde = w_bc = w_ic`
from 1.0 to 1e-4 buys a data residual 2-6x lower and costs a PDE residual **143x to 1166x
higher**. Both numbers are read off the same unweighted quantity, so the trade is
measured rather than inferred.

The residuals logged during training are the raw ones: `PINNLoss.forward` fills
`components` before the weights are applied and `share/training.py:194` writes that dict
straight to `loss/<name>`. Only `loss/total` carries the weights, and it is not comparable
across the two settings — it shrinks by construction when three of four weights fall by
1e-4. Everything below avoids it.

| Condition | Term | `w = 1.0` | `w = 1e-4` | ratio |
|---|---|---|---|---|
| all snapshots | data | 1.456e-05 | 4.615e-06 | **0.32x** |
| all snapshots | PDE | 5.681e-06 | 5.570e-03 | **980x** |
| all snapshots | IC | 2.889e-06 | 3.820e-06 | 1.32x |
| all snapshots | top BC | 4.648e-06 | 9.907e-05 | 21.3x |
| `t=0` excluded | data | 1.308e-05 | 2.079e-06 | **0.16x** |
| `t=0` excluded | PDE | 7.000e-06 | 1.002e-03 | **143x** |
| `t=0` excluded | IC | 4.393e-06 | 5.278e-05 | 12.0x |
| `t=0` excluded | top BC | 3.395e-06 | 3.556e-05 | 10.5x |
| `t=0`, `t=0.4` excluded | data | 1.206e-05 | 5.384e-06 | **0.45x** |
| `t=0`, `t=0.4` excluded | PDE | 9.040e-06 | 1.054e-02 | **1166x** |
| `t=0`, `t=0.4` excluded | IC | 2.428e-06 | 1.971e-04 | **81.2x** |
| `t=0`, `t=0.4` excluded | top BC | 4.266e-06 | 1.535e-04 | 36.0x |

Values at iteration 1000. `bottom` and `surrounding` are left out of the grid and the
table: both sit near 1e-7 for every run and account for about 1% of the objective, so they
separate nothing.

## What the curves show

The PDE row is the clearest. At `w = 1.0` the residual falls to about 1e-5 within 200
iterations and stays there. At `1e-4` it *rises* over the first 50 iterations — to 2e-2,
three orders above where it started — and then holds that level for the rest of the run.
The optimiser is not failing to reduce it; it is trading it away deliberately, because at
1e-4 a unit of PDE residual is worth almost nothing against a unit of data residual.

The IC row explains why the three conditions behaved so differently in
`reports/20260729-1545_cpimlp-physics-weight-ablation`. With every snapshot labelled the
two settings track each other (1.32x) — the `t=0` labels pin the initial condition and the
IC residual has no independent work to do. Drop those labels and the ratio opens to 12x,
and drop `t=0.4` as well and it reaches 81x. That ordering is exactly the ordering of the
`t = 0` temperature error in that report (13 K, 458 K, 659 K apart), which is the same
fact seen from the field instead of the objective.

The data row is where the weaker setting wins, and it wins early: the `1e-4` curves are
below the `1.0` curves from roughly iteration 100 onward in all three conditions, and they
are visibly smoother. Holding the residuals down costs the fit a factor of 2-6 in the term
that is actually being scored.

This is the mechanism behind the unphysical dips reported in
`reports/20260729-1735_cpimlp-physics-weight-scanlines` — the `1e-4` profiles fall below
ambient behind the beam, which a satisfied heat equation would forbid. A PDE residual three
orders of magnitude larger is what "would forbid" stops meaning.

## Sources

Six runs, cpimlp at 175 W, seed 42, L-BFGS for 1000 iterations, 64x3 hidden, labelled `y`
grid padded to index 60. `w_data = 1.0` throughout; the weights column is
`w_pde = w_bc = w_ic`. The same six entries as the two companion reports.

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
| `loss-components.png` | four residuals x three conditions, both settings per panel, log scale |
| `data-loss.png` | the data residual alone, the one term whose weight never moved |
| `loss-components.csv` | 41 logged iterations x 6 runs x 4 terms |
| `loss-components.json` | the same series with the entry names |

The scalars are read out of each entry's own `tensorboard/` event file, not the live
`runs/` directory, which only holds whatever is currently being watched.

## How to reproduce

The six runs are already in `archive/`; the three `1e-4` ones came from

    python train.py cpimlp --run data/torch_20260710-122446_100_250_0.25 \
      --optimizer lbfgs --iterations 1000 --seed 42 --ambient-pad-y-to-index 60 \
      --w-pde 1e-4 --w-bc 1e-4 --w-ic 1e-4 --no-progress \
      --tag lbfgs-small64x3-175w-noval-seed42-pady60-phys1e-4

with `--exclude-t0` and `--exclude-first-snapshots 2` for the other two conditions. Then,
from this directory:

    python make-figures.py
