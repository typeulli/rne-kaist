# rne-am-simulation

Transient thermal simulation of a laser scanning a bare metal plate, as in laser
powder-bed fusion. Two independent solvers for the same problem, so results can
be cross-checked.

## The problem

A Gaussian laser sweeps the top surface of a plate. Heat diffuses through the
solid; the free surfaces lose heat by convection and radiation; the substrate
underneath is held at ambient.

Where the beam goes is a toolpath, not a formula. The default is the single
straight pass along `x` at constant speed this project started from — 40 x 10 x
6 mm, `x0 + v*t` — but `heat_torch.py --pattern` fills an area instead, and then
`q_laser` is switched off over the segments the head travels dark.

```
rho*Cp*dT/dt = k * laplacian(T)                    in the volume
k * grad(T).n = q_laser - q_conv - q_rad           on the top face
k * grad(T).n =        - q_conv - q_rad            on the four sides
T = T_ambient                                       on the bottom face
```

with

```
q_laser = 2*P*eta/(pi*r^2) * exp(-2*((x - xl(t))^2 + (y - yl(t))^2) / r^2)   while lit
q_laser = 0                                                                  while dark
q_conv  = h * (T - T_ambient)
q_rad   = sigma * emiss * (T^4 - T_ambient^4)
```

`(xl(t), yl(t))` and the lit/dark flag come from `toolpath.py`. For the straight
pass they are `x0 + v*t` and `y0`, lit throughout.

Units are mm-g-s throughout, so `k` is W/(mm.K), `rho` is g/mm^3, and the
Stefan-Boltzmann constant is `5.6704e-14` W/(mm^2.K^4).

## Two solvers

| | `heat_fenics.py` | `heat_torch.py` |
|---|---|---|
| method | FEM, CG1 | finite difference, 7-point |
| time | Crank-Nicolson (implicit) | Heun / RK2 (explicit) |
| linear solve | Newton + MUMPS | none |
| hardware | CPU | GPU (batched over laser power) |
| dependency | legacy FEniCS 2019 | PyTorch |

The mesh is a uniform box, so the CG1 stencil collapses to a 7-point difference.
That is what makes the GPU version possible: every time step is one stencil pass,
with no assembly and no factorisation. A seven-power sweep that takes 5.5 hours
across seven CPU processes finishes in about 20 seconds on one GPU.

## Install

`heat_torch.py` needs only PyTorch with CUDA.

```bash
pip install torch numpy
```

`heat_fenics.py` needs **legacy** FEniCS 2019 (`import fenics`), which is not the
same as the current FEniCSx. It is Linux-only, so on Windows use WSL. The
easiest route needs no root:

```bash
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
  | tar -xj bin/micromamba
./bin/micromamba create -y -n fenics -c conda-forge python=3.10 fenics=2019.1.0 numpy
./bin/micromamba run -n fenics python -c "import fenics; print('ok')"
```

Alternatively `apt install python3-dolfin` from `ppa:fenics-packages/fenics`.
Install `python3-dolfin` specifically — the `fenics` metapackage in that PPA now
points at FEniCSx, which has a different API.

## Usage

### GPU (recommended)

```bash
python heat_torch.py \
    --powers 100 125 150 175 200 225 250 \
    --ele_size 0.125 --dt 6.25e-4 \
    --outdir data/sweep
```

All powers advance together as one batched tensor. Defaults are Ti-6Al-4V
(`rho=4.43e-3`, `Cp=0.526`, `k=0.0067`, `eta=0.35`, `emiss=0.40`).

Explicit stepping is stable only while

```
dt < ele_size^2 / (6 * alpha),    alpha = k / (rho * Cp)
```

The solver asserts this on entry. Halving `ele_size` therefore means quartering
`dt`.

### Toolpaths

Without `--pattern` the run makes the straight pass and nothing below applies.
With one it fills an area, and `--total_t` defaults to however long that takes.

```bash
python heat_torch.py --powers 100 125 150 175 200 225 250 \
    --pattern serpentine --domain 20 20 6 --ele_size 0.25 --dt 2.5e-3 \
    --tag serpentine
```

| | | |
|---|---|---|
| `serpentine` | boustrophedon, every turn stays lit | 100% lit |
| `raster` | one direction only, the return made dark | 78% lit |
| `spiral` | rectangular, wound outside in, never lifts | 100% lit |
| `nested_l` | right then up, one L per stroke, return dark | 84% lit |

The percentages are for the default 20 x 20 mm face at `--hatch 3`. `--margin`
insets the tracks from the plate edge, `--jump-speed` sets how fast the head
travels while dark, and `--vel` the scan speed. The patterns want a squarish
plate: on the default 40 x 10 face a serpentine gets two tracks and `nested_l`
reaches only as far as the 10 mm side allows.

`toolpath.py` writes and draws them on their own:

```bash
python toolpath.py --all --domain 20 20 --hatch 3   # -> toolpaths/*.json
python plot_toolpath.py --domain 20 20 --hatch 3    # -> toolpaths/*.png
```

A path written that way is fed back with `--toolpath toolpaths/spiral.json`,
which is also how a hand-authored one gets in: the format is a polyline of nodes
plus, per segment, whether the laser is firing and how fast the head moves.

### CPU

```bash
python heat_fenics.py --P 250 --y0 5.0 --ele_size 0.25 --dt 2.5e-3 \
    --rho 4.43e-3 --Cp 0.526 --k 0.0067 --eta 0.35 --emiss 0.40 \
    --outdir data/fem --tag _250W --no_vtk
```

Run it from the repository root; output paths are relative. `--no_vtk` skips the
ParaView files, which are large. Set `OMP_NUM_THREADS=1` when launching several
runs at once — MUMPS otherwise grabs every core in each process and the runs
spend their time contending rather than solving.

## Output

Both write `data{tag}.npy` under `--outdir`, one row per node per snapshot.

```
heat_torch.py    [x, y, z, t, P, T]     (6 columns)
heat_fenics.py   [x, y, z, t, T]        (5 columns)
```

Snapshots are taken every `--snap_dt` seconds. `heat_fenics.py` also writes
`u.pvd` / `mesh.pvd` for ParaView unless `--no_vtk` is given.

`heat_torch.py` writes each snapshot through to its `.npy` as it is taken rather
than accumulating the sweep and saving at the end: an area-filling path runs
three times as long as the straight pass, and 111 snapshots of a fine 20 x 20 x
6 mm grid at seven powers is 7.9 GB of host memory that does not have to be
spent.

`config.json` carries the whole toolpath under `beam.toolpath` — every node, so
the source term can be rebuilt exactly. It replaced the three scalars
(`scan_speed_mm_s`, `start_x_mm`, `y_mm`) that could only describe a straight
pass; the straight pass now appears there as a two-node path like any other.
Datasets written before that read back too: `toolpath.from_beam` turns those
three scalars into the two-node path they describe, so a reader gets a
`Toolpath` whichever era the run is from.

## Verification

The two solvers agree to 0.14% RMSE on a common `ele_size=0.5` mesh. The residual
is confined to the beam peak: FEniCS projects the Gaussian onto the CG1 basis,
which averages it over the surrounding elements, while the finite-difference
scheme samples it pointwise. Replacing the point sample with the exact cell
average closes 84% of the peak gap. Away from the beam the two agree to 0.03%.

Independent of that cross-check:

- the discrete surface integral of `q_laser` matches `eta*P` to machine precision;
- global energy balance, `dU/dt` against the closed-surface flux integral, closes
  to 0.007% and converges at second order under refinement;
- Heun converges at second order in time (measured 2.01–2.04).

Peak temperature is not mesh-converged on coarse grids. The thermal penetration
depth of the moving source is `alpha/v = 0.288` mm, so `ele_size=0.5` does not
resolve the boundary layer at all and the peak is 4% low. At `ele_size=0.125` the
peak error is about 0.35% of the temperature rise, judged against a Richardson
extrapolation of the solver's own refinement sequence.

## A note on the flux sign

The top-surface flux here is `q_laser - q_conv - q_rad`. Convection and radiation
cool the body. Reference implementations of this problem sometimes add all three,
which makes the `T^4` term a positive feedback: above a runaway threshold of
roughly `(k / (4 * sigma * emiss * dz))^(1/3)` the temperature diverges. For
Ti-6Al-4V that threshold is near 5290 K, and a 700 W scan fails to converge.
