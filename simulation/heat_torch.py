"""GPU finite-difference twin of heat_fenics.py.

Same PDE, same boundary conditions, same material model -- but on the uniform
BoxMesh grid the CG1 stencil collapses to a 7-point difference, so the whole
sweep runs as one batched tensor on the GPU.

    rho*Cp*dT/dt = k * laplacian(T)                     in the volume
    k * grad(T).n = q_laser - q_conv - q_rad            on the top face
    k * grad(T).n =        - q_conv - q_rad             on the four sides
    T = ambient                                          on the bottom face

Robin faces are imposed with ghost nodes, which keeps the interior stencil
second-order right up to the boundary:

    ghost = neighbour_inside + 2*dx*Q/k

Heun / predictor-corrector stepping gives second-order accuracy in time, but it
still has an explicit diffusion stability limit, so the caller is expected to
respect that (assert below).  Powers are stacked along the batch dimension, so
the seven runs advance together.

Where the beam goes is ``toolpath.py``'s business, not this file's.  The source
term asks it for a beam centre at whatever time it is stepping to -- including
Heun's half step -- and for whether the laser is firing there at all, so a
pattern that lifts between tracks simply has no source term over those segments.
Given no ``--pattern`` or ``--toolpath`` the run reproduces the single straight
pass along ``x`` that this solver has always made.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import toolpath
from toolpath import Toolpath

REPO = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- geometry
DOMAIN = (40.0, 10.0, 6.0)  # mm -- the default plate; --domain overrides it
X0, Y0 = 5.0, 5.0  # where the straight pass starts, mm
R_BEAM = 1.5  # mm
VEL = 10.0  # mm/s
T_AMB = 298.0  # K
RBOLTZ = 5.6704e-14  # W/(mm^2 K^4)

# How far inside its own step a Heun stage looks for its move, s: far under a step,
# far over the rounding of n * dt.
STAGE_EPS = 1e-7


def make_grid(domain, ele, device, dtype):
    nx, ny, nz = (int(round(L / ele)) + 1 for L in domain)
    x = torch.linspace(0.0, domain[0], nx, device=device, dtype=dtype)
    y = torch.linspace(0.0, domain[1], ny, device=device, dtype=dtype)
    z = torch.linspace(0.0, domain[2], nz, device=device, dtype=dtype)
    return x, y, z


def snapshot_plan(total_t: float, dt: float, snap_dt: float) -> tuple[int, int, int]:
    """``(nsnaps, nsteps, snap_every)``, so a writer can be sized before solving."""
    nsteps = int(round(total_t / dt))
    snap_every = max(1, int(round(snap_dt / dt)))
    return nsteps // snap_every + 1, nsteps, snap_every


def surface_flux(T_face, k, h, eta, emiss, q_laser=None):
    """Q = k*grad(T).n_out, i.e. net flux *into* the body."""
    Q = -h * (T_face - T_AMB) - RBOLTZ * emiss * (T_face**4 - T_AMB**4)
    if q_laser is not None:
        Q = Q + q_laser
    return Q


def rhs_temperature(T, t, xg, yg, amp, alpha, k, h, eta, emiss, dx, dy, dz, path):
    """Return dT/dt for the finite-difference heat model at time t.

    The beam centre comes from ``path`` rather than from ``x0 + v*t``, and a
    segment travelled with the laser off gets no source term at all -- not a
    Gaussian of zero height, which would cost a full ``exp`` over the face for
    nothing. ``surface_flux`` already treats a missing ``q_laser`` that way.
    """
    beam_x, beam_y, firing = path.position(t)
    q_laser = (
        amp
        * torch.exp(
            -2.0
            * ((xg - float(beam_x)) ** 2 + (yg - float(beam_y)) ** 2)
            / R_BEAM**2
        )
        if firing
        else None
    )

    Tp = torch.empty(
        (T.shape[0], T.shape[1] + 2, T.shape[2] + 2, T.shape[3] + 2),
        device=T.device,
        dtype=T.dtype,
    )
    Tp[:, 1:-1, 1:-1, 1:-1] = T

    Qx0 = surface_flux(T[:, 0, :, :], k, h, eta, emiss)
    Qx1 = surface_flux(T[:, -1, :, :], k, h, eta, emiss)
    Tp[:, 0, 1:-1, 1:-1] = T[:, 1, :, :] + 2.0 * dx * Qx0 / k
    Tp[:, -1, 1:-1, 1:-1] = T[:, -2, :, :] + 2.0 * dx * Qx1 / k

    Qy0 = surface_flux(T[:, :, 0, :], k, h, eta, emiss)
    Qy1 = surface_flux(T[:, :, -1, :], k, h, eta, emiss)
    Tp[:, 1:-1, 0, 1:-1] = T[:, :, 1, :] + 2.0 * dy * Qy0 / k
    Tp[:, 1:-1, -1, 1:-1] = T[:, :, -2, :] + 2.0 * dy * Qy1 / k

    Qz1 = surface_flux(T[:, :, :, -1], k, h, eta, emiss, q_laser=q_laser)
    Tp[:, 1:-1, 1:-1, -1] = T[:, :, :, -2] + 2.0 * dz * Qz1 / k
    Tp[:, 1:-1, 1:-1, 0] = T[:, :, :, 1]  # unused: bottom is Dirichlet

    c = Tp[:, 1:-1, 1:-1, 1:-1]
    lap = (
        (Tp[:, 2:, 1:-1, 1:-1] + Tp[:, :-2, 1:-1, 1:-1] - 2.0 * c) / dx**2
        + (Tp[:, 1:-1, 2:, 1:-1] + Tp[:, 1:-1, :-2, 1:-1] - 2.0 * c) / dy**2
        + (Tp[:, 1:-1, 1:-1, 2:] + Tp[:, 1:-1, 1:-1, :-2] - 2.0 * c) / dz**2
    )

    dTdt = alpha * lap
    dTdt[:, :, :, 0] = 0.0
    return dTdt


class StagePath:
    """``path`` as one Heun stage of the step ``[t, t + dt]`` sees it.

    ``path.position`` at a node's own time gives the move that *starts* there. A step
    ending on a lit -> dark node therefore had the beam lit in its first stage and
    dark in its second, which lost half that step's heat: every switch on the step
    grid acted ``dt / 2`` early, and a scan followed by cooling ended ``dt / 2`` late.
    Here the first stage (``"start"``) fires as the move that starts at ``t`` does and
    the second (``"end"``) as the move that ends at ``t + dt``; outside the scan the
    beam is off. The beam centre is the path's own.
    """

    def __init__(self, path: Toolpath, side: str) -> None:
        self.path = path
        self.shift = STAGE_EPS if side == "start" else -STAGE_EPS

    def position(self, t):
        beam_x, beam_y, _ = self.path.position(t)
        q = float(t) + self.shift
        i = np.searchsorted(self.path.t_nodes, q, side="right") - 1
        i = int(np.clip(i, 0, len(self.path.on) - 1))
        return beam_x, beam_y, bool(self.path.on[i]) and 0.0 <= q <= self.path.duration


def solve(
    powers,
    path,
    domain,
    ele,
    dt,
    total_t,
    snap_dt,
    rho,
    Cp,
    k,
    h,
    eta,
    emiss,
    device="cuda",
    dtype=torch.float64,
    progress=True,
    sink=None,
):
    """Step the plate through ``total_t`` while ``path`` drags the beam over it.

    ``sink``, if given, is called as ``sink(index, t, T)`` for every snapshot and
    nothing is retained here. That is what a run long enough to fill an area
    needs: 111 snapshots of a 20 x 20 x 6 mm plate at seven powers is 7.9 GB, and
    holding them to be written at the end asks for that much RAM on top of
    whatever the writer then needs. With a sink the peak is one snapshot.
    Without one the snapshots come back stacked, which is convenient for a short
    run and impossible for a long one.
    """
    alpha = k / (rho * Cp)
    dt_max = ele**2 / (6.0 * alpha)
    assert (
        dt < dt_max
    ), f"explicit diffusion stepping unstable: dt={dt:.3e} >= {dt_max:.3e}"

    x, y, z = make_grid(domain, ele, device, dtype)
    nx, ny, nz = len(x), len(y), len(z)
    B = len(powers)
    P = torch.tensor(powers, device=device, dtype=dtype).view(B, 1, 1)

    T = torch.full((B, nx, ny, nz), T_AMB, device=device, dtype=dtype)

    # laser footprint depends on (x, y, t); precompute the spatial parts
    xg = x.view(nx, 1)
    yg = y.view(1, ny)
    amp = 2.0 * P * eta / (np.pi * R_BEAM**2)  # (B,1,1)

    nsnaps, nsteps, snap_every = snapshot_plan(total_t, dt, snap_dt)
    dx = dy = dz = ele
    first, second = StagePath(path, "start"), StagePath(path, "end")

    # Snapshots live on the host, never on the device: keeping them there and
    # stacking at the end needs twice their size in VRAM, which a 3 s run at
    # snap_dt = 0.03 (101 snapshots, 7.2 GB) does not have. Copying each one
    # across as it is taken costs a few milliseconds a snapshot and nothing else.
    # Where they go from there is the caller's -- straight out through `sink`, or
    # into a buffer allocated once.
    keep = sink is None
    snaps_T = torch.empty((B, nsnaps, nx, ny, nz), dtype=dtype) if keep else None
    snaps_t = torch.zeros(nsnaps, dtype=dtype)
    if keep:
        snaps_T[:, 0] = T.cpu()
    else:
        sink(0, 0.0, T)
    si = 1
    t0 = time.time()

    for n in range(nsteps):
        t = n * dt
        k1 = rhs_temperature(T, t, xg, yg, amp, alpha, k, h, eta, emiss, dx, dy, dz, first)

        T_pred = T + dt * k1
        T_pred[:, :, :, 0] = T_AMB

        k2 = rhs_temperature(
            T_pred, t + dt, xg, yg, amp, alpha, k, h, eta, emiss, dx, dy, dz, second
        )

        T = T + 0.5 * dt * (k1 + k2)
        T[:, :, :, 0] = T_AMB  # Dirichlet bottom

        if (n + 1) % snap_every == 0 and si < nsnaps:
            now = (n + 1) * dt
            if keep:
                snaps_T[:, si] = T.cpu()
            else:
                sink(si, now, T)
            snaps_t[si] = now
            si += 1
            if progress:
                el = time.time() - t0
                done = (n + 1) / nsteps
                bx, by, firing = path.position(now)
                print(
                    f"\r{done*100:5.1f}%  step {n+1}/{nsteps}  "
                    f"t={now:.2f}s  beam=({float(bx):5.1f},{float(by):5.1f})"
                    f"{'*' if firing else ' '}  Tmax={T.max().item():7.1f}K  "
                    f"[{el:.0f}s elapsed, {el/done - el:.0f}s left]",
                    end="",
                    flush=True,
                )
    if progress:
        print()

    return x, y, z, snaps_t, snaps_T


class RowWriter:
    """One ``data_<P>W.npy`` per power, filled a snapshot at a time.

    Each file is ``[x, y, z, t, P, T]``, one row per node per snapshot, laid out
    with ``t`` outermost -- which is the order the solver produces them in, so a
    snapshot is one contiguous block and can be written the moment it is taken.
    That is the point: the sweep used to be accumulated in host memory and
    written afterwards, and an area-filling toolpath makes that accumulation
    larger than the machine's free RAM. Here the peak is one snapshot, and the
    files are memmaps, so the 6.8 GB a power comes to on the fine grid never
    exists in memory either.

    ``T`` ranges are tracked as the blocks go past rather than read back at the
    end, which on a 47 GB sweep would mean reading all of it again to print two
    numbers.
    """

    def __init__(self, outdir: Path, powers, x, y, z, nsnaps: int) -> None:
        X, Y, Z = torch.meshgrid(x.cpu(), y.cpu(), z.cpu(), indexing="ij")
        self.coords = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1).numpy()
        self.N = self.coords.shape[0]
        self.powers = [float(P) for P in powers]
        self.paths = [outdir / f"data_{int(P)}W.npy" for P in powers]
        self.out = [
            np.lib.format.open_memmap(p, mode="w+", dtype=np.float64,
                                      shape=(nsnaps * self.N, 6))
            for p in self.paths
        ]
        self.lo = np.full(len(self.powers), np.inf)
        self.hi = np.full(len(self.powers), -np.inf)
        self.shape = (nsnaps * self.N, 6)

    def __call__(self, index: int, t: float, T) -> None:
        field = T.cpu().numpy()  # (B, nx, ny, nz)
        for b, out in enumerate(self.out):
            block = out[index * self.N : (index + 1) * self.N]
            block[:, 0:3] = self.coords
            block[:, 3] = float(t)
            block[:, 4] = self.powers[b]
            block[:, 5] = field[b].reshape(-1)
            self.lo[b] = min(self.lo[b], float(field[b].min()))
            self.hi[b] = max(self.hi[b], float(field[b].max()))

    def close(self) -> None:
        for out in self.out:
            out.flush()
        self.out = []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--powers", type=float, nargs="+", default=[100, 125, 150, 175, 200, 225, 250]
    )
    ap.add_argument("--ele_size", type=float, default=0.25)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument(
        "--total_t", type=float, default=None,
        help="seconds to integrate; default is however long the toolpath takes "
             "(3.0 for the straight pass). A longer value lets the plate cool "
             "with the beam parked and dark",
    )
    ap.add_argument("--snap_dt", type=float, default=0.1)
    ap.add_argument(
        "--domain", type=float, nargs=3, default=list(DOMAIN), metavar=("X", "Y", "Z"),
        help="plate size in mm (default: 40 10 6). An area-filling pattern wants "
             "something square, e.g. 20 20 6",
    )

    scan = ap.add_argument_group("toolpath", "how the beam crosses the plate")
    scan.add_argument(
        "--pattern", choices=list(toolpath.PATTERNS), default=None,
        help="build this pattern over the domain; omit for the straight pass",
    )
    scan.add_argument("--toolpath", type=Path, default=None,
                      help="a toolpath .json written by toolpath.py, used as-is")
    scan.add_argument("--hatch", type=float, default=3.0, help="track spacing, mm")
    scan.add_argument("--margin", type=float, default=3.0, help="inset from the edge, mm")
    scan.add_argument("--vel", type=float, default=VEL,
                      help="scan speed while the laser is on, mm/s -- the straight "
                           "pass obeys it too")
    scan.add_argument("--jump-speed", type=float, default=30.0,
                      help="travel speed while the laser is off, mm/s")
    ap.add_argument("--rho", type=float, default=4.43e-3)
    ap.add_argument("--Cp", type=float, default=0.526)
    ap.add_argument("--k", type=float, default=0.0067)
    ap.add_argument("--h", type=float, default=2e-5)
    ap.add_argument("--eta", type=float, default=0.35)
    ap.add_argument("--emiss", type=float, default=0.40)
    ap.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="where to write; default data/torch_<stamp>_<minP>_<maxP>_<ele>[-<tag>]",
    )
    ap.add_argument("--tag", type=str, default=None, help="suffix on the run directory")
    ap.add_argument("--device", type=str, default="cuda")
    a = ap.parse_args()

    dev = a.device if torch.cuda.is_available() else "cpu"

    # The path first: it is what sets the default duration, and a run whose
    # toolpath does not fit the plate should fail here rather than after an hour
    # of stepping.
    if a.toolpath is not None:
        path = Toolpath.load(a.toolpath)
    elif a.pattern is not None:
        path = toolpath.build(
            a.pattern, a.domain[:2], a.hatch, a.vel, a.jump_speed, a.margin
        )
    else:
        path = None

    total_t = a.total_t if a.total_t is not None else (path.duration if path else 3.0)
    if path is None:
        path = toolpath.straight_pass((X0, Y0), a.vel, total_t)

    x0, y0, x1, y1 = path.bounds
    if x0 < 0 or y0 < 0 or x1 > a.domain[0] or y1 > a.domain[1]:
        raise SystemExit(
            f"toolpath spans [{x0:g}, {y0:g}] to [{x1:g}, {y1:g}] mm, which leaves "
            f"the {a.domain[0]:g} x {a.domain[1]:g} mm plate"
        )

    nsnaps, nsteps, _ = snapshot_plan(total_t, a.dt, a.snap_dt)
    print(
        f"device={dev}  ele={a.ele_size}  dt={a.dt:.2e}  "
        f"powers={[int(p) for p in a.powers]}\n"
        f"domain={a.domain[0]:g}x{a.domain[1]:g}x{a.domain[2]:g} mm  "
        f"toolpath={path.name}  {path.duration:.2f} s  "
        f"{100 * path.lit_time / path.duration:.0f}% lit\n"
        f"total_t={total_t:g} s  {nsteps} steps  {nsnaps} snapshots"
    )

    # The run directory is named the way archive/ entries are, so a dataset and the
    # trainings fitted to it read the same: <who>_<stamp>_<minP>_<maxP>_<spacing>.
    if a.outdir:
        outdir = Path(a.outdir)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        lo, hi = int(min(a.powers)), int(max(a.powers))
        name = f"torch_{stamp}_{lo}_{hi}_{a.ele_size:g}"
        outdir = REPO / "data" / (f"{name}-{a.tag}" if a.tag else name)
    outdir.mkdir(parents=True, exist_ok=True)

    # The writer is opened before the solve so the snapshots have somewhere to go
    # as they are taken; sizing it needs the grid, which is cheap to lay out twice.
    gx, gy, gz = make_grid(a.domain, a.ele_size, "cpu", torch.float64)
    writer = RowWriter(outdir, a.powers, gx, gy, gz, nsnaps)

    started = time.time()
    x, y, z, ts, _ = solve(
        a.powers,
        path,
        a.domain,
        a.ele_size,
        a.dt,
        total_t,
        a.snap_dt,
        a.rho,
        a.Cp,
        a.k,
        a.h,
        a.eta,
        a.emiss,
        device=dev,
        sink=writer,
    )
    writer.close()
    print(
        f"grid {len(x)}x{len(y)}x{len(z)} = {len(x)*len(y)*len(z)} nodes, "
        f"{len(ts)} snapshots"
    )
    for b, P in enumerate(a.powers):
        print(
            f"saved {writer.paths[b].name}  shape={writer.shape}  "
            f"T=[{writer.lo[b]:.1f}, {writer.hi[b]:.1f}] K"
        )

    # Every number needed to reproduce this run, next to the bytes it produced.
    # Without it the only record of which parameters made which dataset was a log
    # file somewhere else, which is no record at all.
    (outdir / "config.json").write_text(
        json.dumps(
            {
                "solver": "heat_torch.py",
                "scheme": "7-point finite difference, Heun in time",
                "wall_s": round(time.time() - started, 1),
                "device": dev,
                "powers_W": [float(p) for p in a.powers],
                "grid": {"nx": len(x), "ny": len(y), "nz": len(z), "nt": len(ts)},
                "ele_size_mm": a.ele_size,
                "dt_s": a.dt,
                "total_t_s": total_t,
                "snap_dt_s": a.snap_dt,
                "domain_mm": list(a.domain),
                # The beam used to be four scalars, which could only ever describe
                # a straight pass. The path itself goes in now -- every node, so
                # the source term can be rebuilt exactly rather than approximately.
                "beam": {"radius_mm": R_BEAM, "toolpath": path.to_dict()},
                "material": {
                    "rho_g_mm3": a.rho,
                    "Cp_J_gK": a.Cp,
                    "k_W_mmK": a.k,
                    "h_W_mm2K": a.h,
                    "eta": a.eta,
                    "emissivity": a.emiss,
                },
                "T_ambient_K": T_AMB,
            },
            indent=2,
        )
    )
    print(f"\nwrote {outdir}/config.json")
    print(f"     {outdir}")
