# Does the predicted melt-pool peak drift upward in time -- and do the fixes fix it?

Three power-blind controls, six conditions each, one seed. The conditions are the ones
an earlier round of figures was collected under: exclude the first time step, exclude the
first two, pad the y grid with ambient labels, and the four combinations. The question
they were collected to answer is whether the model's peak temperature on the scan plane
drifts *upward* relative to the solver's as `t` grows -- an artefact, because the true
peak is flat once the melt pool is established.

**On this code there is no drift that survives across conditions: nine of the eighteen
late-window slopes are positive and nine are negative.** The earlier rising trend was
measured on a different setup -- 64x3 instead of 256x4, L-BFGS instead of Adam, a single
175 W power with no validation split at all -- and none of those differences has been
isolated here, so this report says the trend is absent under these conditions, not that
any one change removed it.

The eighteen are not noise around zero, though, and the structure in them points somewhere
uncomfortable. **Ambient y padding shifts the drift upward in seven of the nine pairs where
it can be compared, by up to +29 K/s, and it makes the steady-state peak error worse in six
of those nine.** The feature that was added to stop the peak drifting is the one variable
here that reliably makes it drift. Excluding time steps, meanwhile, does what losing data
should: about 1 K of validation RMSE per step dropped.

## The numbers

Validation is typeulli's: a random 10% of *rows*, drawn from all seven powers. Not a
held-out power -- the row next to a validation point is in the training set, so this is
near-interpolation, and the easiest of the three arrangements this repository has scored
under. The other two were a whole power kept out (`--holdout 175`, the old
`share/harness.py` default) and nothing kept out at all (`-noval`, which followed from
pinning training to a single power). **The numbers below are not comparable to either.**

| condition | `cmlp` | `cgmlp` | `cpimlp` |
|---|---|---|---|
| `seed42` | **12.905** | **12.896** | **12.912** |
| `seed42-no-t0` | 13.819 | 13.834 | 13.817 |
| `seed42-no-t0-t0p4` | 14.231 | 14.240 | 14.197 |
| `seed42-pady60` | 12.999 | 12.916 | 13.009 |
| `seed42-pady60-no-t0` | 13.783 | 13.779 | 13.782 |
| `seed42-pady60-no-t0-t0p4` | 14.418 | 14.390 | 14.413 |

Read across a row: the three models agree to within 0.1 K everywhere. **`cpimlp` is no
longer the outlier it used to be.** Its PDE, boundary and initial-condition terms now carry
upstream's `1e-4` weights against a data weight of `1.0`, so the physics is a nudge rather
than the bulk of the objective, and what is left is `cmlp` with a small regulariser. That
is the honest reading of a 0.007 K gap: on this split the physics is doing nothing either
way.

Read down a column and only one thing moves: how many time steps were dropped. One step
costs ~0.9 K, two cost ~1.3 K, and padding shifts nothing by more than 0.22 K in either
direction. On this metric padding is invisible. Hold on to that -- the next section is
about how badly this metric can miss.

## The drift

Measured as the least-squares slope of `peak(model) - peak(solver)` in K/s, over the steps
the run was trained on. `--exclude` contracts the normalised domain along with the data, so
earlier steps are extrapolation and are left out of every fit here.

Fitted twice, because the first fit is contaminated. At the earliest heated step the model
is still recovering from the ambient field one step before it, and the delta there is
large -- +113 K in one case -- which drags a line through the whole run steeply downward
for a reason that is not a trend. The second fit starts at `t = 1.2 s`, where every run is
in steady scanning.

Each cell is *all trained steps / from 1.2 s*, in K/s.

| condition | `cmlp` | `cgmlp` | `cpimlp` |
|---|---|---|---|
| `seed42` | −8.86 / −1.07 | −3.47 / −11.90 | −14.50 / **+7.35** |
| `seed42-no-t0` | −1.60 / −6.87 | −5.51 / −2.92 | +13.34 / **+12.50** |
| `seed42-no-t0-t0p4` | −4.03 / −6.95 | −9.27 / −11.55 | +0.11 / −3.97 |
| `seed42-pady60` | −10.43 / **+21.25** | +6.07 / +3.10 | −25.21 / **+8.47** |
| `seed42-pady60-no-t0` | +12.05 / +6.20 | +8.71 / +1.50 | +5.11 / **+9.75** |
| `seed42-pady60-no-t0-t0p4` | −0.65 / −5.12 | −10.47 / −14.10 | +27.22 / **+25.25** |

Nine positive, nine negative, so there is no drift in the aggregate. But the signs are not
scattered. `cmlp` and `cgmlp` agree on all six conditions, and the split between the two
halves of the table is almost clean: **every unpadded condition is negative on `cmlp` and
`cgmlp`, and `pady60` and `pady60-no-t0` are positive on all three models.**

Pair each padded run against the unpadded run at the same `--exclude`, late fit against
late fit, and the shift is one direction:

| `--exclude` | `cmlp` | `cgmlp` | `cpimlp` |
|---|---|---|---|
| 0 | **+22.32** | **+15.00** | +1.12 |
| 1 | **+13.07** | +4.42 | −2.75 |
| 2 | +1.83 | −2.55 | **+29.22** |

Seven of nine positive, median +4.42 K/s. **Padding is the one variable in this sweep that
moves the drift in a consistent direction, and the direction is up.** That is the opposite
of what it was added for.

The one column that leans on its own is `cpimlp`: five of six late slopes are positive.
Over the 1.6 s window that is 12 to 40 K on a 1650 K peak -- under 2.5% -- and it is one
seed, so it is worth a second seed before it is worth a sentence.

## What the conditions actually cost

Peak error over the steady window, `mean |peak(model) − peak(solver)|` for `t ≥ 1.2 s`:

| condition | `cmlp` | `cgmlp` | `cpimlp` |
|---|---|---|---|
| `seed42` | 12.8 K | 12.1 K | 18.1 K |
| `seed42-pady60` | 18.1 K | 42.5 K | 38.6 K |
| `seed42-no-t0` | **9.0 K** | **8.6 K** | **7.8 K** |
| `seed42-pady60-no-t0` | 7.2 K | 32.4 K | 6.6 K |
| `seed42-no-t0-t0p4` | 45.4 K | 11.8 K | 16.3 K |
| `seed42-pady60-no-t0-t0p4` | 33.0 K | 21.0 K | 20.0 K |

**Padding makes the peak worse in six of the nine pairs**, and on `cgmlp` it is not close:
12.1 K becomes 42.5 K, 8.6 K becomes 32.4 K.

Look at what `--pad-y-to-index 60` puts in the training set and that stops being a
surprise. The corpus goes from 8,317,260 training rows to 12,374,460: **4.06 million
ambient rows, a third of everything the network sees.** They are all the same temperature,
they are all in the coldest part of the range, and any fit gets them right almost
immediately. After that they are a standing pull toward the cold field for the rest of
training, and the melt pool -- a few hundred rows out of eight million -- is what gives.
Padding was added to stop the network inventing structure past the edge of the
solver's grid, which it does; the price was never priced.

And the validation score would never have told you. `seed42` against `seed42-pady60` on
`cgmlp` is 12.896 K against 12.916 K -- a fifth of a percent, indistinguishable from
nothing. The peak over the same two runs is 12.1 K against 42.5 K, a factor of 3.5.
**A field-wide RMSE is dominated by the cold bulk, and the melt pool cannot move it.**
Whatever these models are for, it is the pool, so the pool is what has to be scored --
and right now nothing in the training loop selects on it. `BestCheckpoint` tracks
`val_rmse` alone.

`seed42-no-t0` is the best condition for peak accuracy on all three models, and it is also
the condition that costs 0.9 K of validation RMSE. Dropping `t = 0` removes a step where
the field is uniformly ambient and the network is fitting a discontinuity in time; the pool
gets better and the bulk gets worse. Which of those matters is a choice, not a result.

`cmlp seed42-no-t0-t0p4` at 45.4 K is the worst cell in the table and does not fit that
story -- `cgmlp` and `cpimlp` under the same condition sit at 11.8 K and 16.3 K. One seed,
one outlier; noted, not explained.

## Reading the figures

Each PNG is a scan line at 175 W: three snapshots through the melt pool, the prediction
against the solver on the left and the residual beside it, and a bottom panel tracking the
**peak temperature on the whole plane** -- solver and model -- at every stored step, with
each point's value written beside it.

**Every figure carries its own settings in the top-left corner** -- the model, the tag the
run was filed under, and the line that separates it from the other five: seed, exclusions,
padding, width, optimiser, iteration budget, validation split. Nothing in this folder has
to be identified by its filename.

That bottom panel is the one to read for this report. The tables above are summaries of it.

**Every peak panel in this folder is pinned to the same window, 1540 to 1720 K** -- the
overlays included. Fitting each panel to its own run is right for a figure read alone and
wrong for a folder of them: a model 60 K high and a model 60 K low each fill their frame,
and the two look alike until you read the ticks. The measured range across all eighteen
runs, over their trained and heated steps, is 1551.9 to 1710.1 K.

Two things leave the frame as a result. `t = 0` is the plate before the laser reaches it, uniformly
ambient, and sits 1250 K below the window. And where `--exclude` dropped steps -- the
shaded span -- the network is outside the domain it was normalised over and free to do
anything. Both exits are annotated on the plot rather than left as a curve that appears
to stop.

The three snapshots follow the same rule. The default cuts land at 0.4 / 1.6 / 2.4 s, so
the `no-t0-t0p4` runs -- trained from 0.8 s -- would spend their top row on an
extrapolation while every other run shows a fit, and the column would not be comparable.
Those runs cut at 0.8 / 1.6 / 2.4 s instead. A snapshot that does land inside an excluded
span is titled in the prediction colour and labelled `-- excluded from training`.

The figures were drawn from each entry's `checkpoint.pt` with the current
`share/scanline.py`, not copied out of the entry -- the `scanline.png` sealed inside each
entry still has the older panel, with error curves on the left axis and the temperatures
on a twin. The entries are records and are left as they were written.

## All three on one axis

`peak-comparison/peak_<condition>.png` puts the bottom panel of all three models on a
single set of axes, one file per condition, with the solver drawn once as the reference it
is. Six figures, and they are the fastest way to see the argument above:

`peak_seed42.png` -- the three sit within ±20 K of the solver and cross it repeatedly. No
shared shape.

`peak_seed42-pady60.png` -- the same three, padded. `cgmlp` runs 40 to 60 K high for the
entire scan, `cmlp` swings 1552 → 1679 → 1614 → 1678, and `cpimlp` sits 30 to 60 K low.
The vertical spread roughly triples and none of it is toward the solver.

The curves are read out of the training logs, not recomputed -- the history block each run
printed while `share/scanline.py` drew its figure. They are the same numbers as the
per-model figures, plotted together.

## What this cannot tell you

**One seed per cell, and the padding claim needs more than that.** Arguing *no* trend from
scattered signs is the safe direction to be wrong in; arguing that padding shifts the drift
upward is not. That claim rests on nine paired differences, seven of one sign, with no
error bar under any of them -- and two of the seven are under 2 K/s, which is nothing.
Three seeds per cell would settle it, and until they exist this is a lead, not a result.

**The validation split does not test power generalisation.** It is a random tenth of the
rows, so the model has seen the neighbours of every point it is scored on. These are
control models, blind to `P` by construction, so a power-holdout score would be a different
and much harder number. The `--holdout` flag that produced those numbers lived in
`share/harness.py` and went out with it; upstream never had one.

**The earlier rising trend is unexplained, not refuted.** It was real on the runs it was
measured on. Three things differ here at once. Reverting them one at a time -- `--hidden
64 64 64`, `--optimizer lbfgs`, and a single-power corpus -- is the experiment that would
name the cause, and it has not been run.

## Sources

Dataset: `data/torch_20260710-122446_100_250_0.25` -- seven powers, 100 to 250 W, 0.25 mm.
Every entry carries its own `config.json`, `metrics.json`, `git.txt` and a snapshot of the
code that ran. Each figure below was rendered from that entry's `checkpoint.pt`:

```powershell
python -m share.scanline --model cmlp `
    --checkpoint archive/<entry>/checkpoint.pt `
    --data-dir data/torch_20260710-122446_100_250_0.25 `
    --power 175 --times 0.5 1.5 2.5 --trained-from <0.4 x --exclude>
```

| Figure | Archive entry |
|---|---|
| `cmlp/cmlp_seed42.png` | `archive/20260803-100902_cmlp_100_250_0.25-seed42` |
| `cmlp/cmlp_seed42-no-t0.png` | `archive/20260803-100938_cmlp_100_250_0.25-seed42-no-t0` |
| `cmlp/cmlp_seed42-no-t0-t0p4.png` | `archive/20260803-101015_cmlp_100_250_0.25-seed42-no-t0-t0p4` |
| `cmlp/cmlp_seed42-pady60.png` | `archive/20260803-101050_cmlp_100_250_0.25-seed42-pady60` |
| `cmlp/cmlp_seed42-pady60-no-t0.png` | `archive/20260803-101127_cmlp_100_250_0.25-seed42-pady60-no-t0` |
| `cmlp/cmlp_seed42-pady60-no-t0-t0p4.png` | `archive/20260803-101203_cmlp_100_250_0.25-seed42-pady60-no-t0-t0p4` |
| `cgmlp/cgmlp_seed42.png` | `archive/20260803-101428_cgmlp_100_250_0.25-seed42` |
| `cgmlp/cgmlp_seed42-no-t0.png` | `archive/20260803-101509_cgmlp_100_250_0.25-seed42-no-t0` |
| `cgmlp/cgmlp_seed42-no-t0-t0p4.png` | `archive/20260803-101551_cgmlp_100_250_0.25-seed42-no-t0-t0p4` |
| `cgmlp/cgmlp_seed42-pady60.png` | `archive/20260803-101632_cgmlp_100_250_0.25-seed42-pady60` |
| `cgmlp/cgmlp_seed42-pady60-no-t0.png` | `archive/20260803-101714_cgmlp_100_250_0.25-seed42-pady60-no-t0` |
| `cgmlp/cgmlp_seed42-pady60-no-t0-t0p4.png` | `archive/20260803-101756_cgmlp_100_250_0.25-seed42-pady60-no-t0-t0p4` |
| `cpimlp/cpimlp_seed42.png` | `archive/20260803-101837_cpimlp_100_250_0.25-seed42` |
| `cpimlp/cpimlp_seed42-no-t0.png` | `archive/20260803-102519_cpimlp_100_250_0.25-seed42-no-t0` |
| `cpimlp/cpimlp_seed42-no-t0-t0p4.png` | `archive/20260803-103201_cpimlp_100_250_0.25-seed42-no-t0-t0p4` |
| `cpimlp/cpimlp_seed42-pady60.png` | `archive/20260803-103842_cpimlp_100_250_0.25-seed42-pady60` |
| `cpimlp/cpimlp_seed42-pady60-no-t0.png` | `archive/20260803-104524_cpimlp_100_250_0.25-seed42-pady60-no-t0` |
| `cpimlp/cpimlp_seed42-pady60-no-t0-t0p4.png` | `archive/20260803-105204_cpimlp_100_250_0.25-seed42-pady60-no-t0-t0p4` |

`_scores.json` holds the validation table, `_drift.json` the slope and peak-error tables,
both read back out of those entries and their logs.

## How to reproduce

```powershell
$RUN = "data/torch_20260710-122446_100_250_0.25"

foreach ($m in "cmlp","cgmlp","cpimlp") {
    python train.py $m --run $RUN --seed 42 --exclude 0 --tag seed42
    python train.py $m --run $RUN --seed 42 --exclude 1 --tag seed42-no-t0
    python train.py $m --run $RUN --seed 42 --exclude 2 --tag seed42-no-t0-t0p4
    python train.py $m --run $RUN --seed 42 --exclude 0 --pad-y-to-index 60 --tag seed42-pady60
    python train.py $m --run $RUN --seed 42 --exclude 1 --pad-y-to-index 60 --tag seed42-pady60-no-t0
    python train.py $m --run $RUN --seed 42 --exclude 2 --pad-y-to-index 60 --tag seed42-pady60-no-t0-t0p4
}
```

Defaults do the rest: 256 wide and four deep, SiLU, Adam over 20 epochs of 1,000 steps
(`cpimlp`: 20,000 iterations with `--w-pde/-bc/-ic` at `1e-4`), a random 10% row split for
validation, and the scan line cut at 175 W. `cmlp` and `cgmlp` take about 40 s each on an
RTX 5060 Ti; `cpimlp` takes 400 s.
