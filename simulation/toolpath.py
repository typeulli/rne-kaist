"""Where the beam is, and whether it is firing.

``heat_torch.py`` has always put the beam at ``x0 + v*t`` on a fixed ``y``: one
straight pass at constant speed, which is a single laser vector rather than a
scan strategy. A real build fills an area, and *how* it fills it -- the order the
vectors are laid, which way each one runs, how long the metal beside a track has
had to cool before its neighbour arrives -- is most of what sets the thermal
history. This module writes that path down so the solver can be handed one.

A toolpath here is a polyline. Nodes, and for each segment between them whether
the laser is on and how fast the head moves; everything else follows. Arc length
over speed is the time a segment takes, the cumulative sum is the time at every
node, and :meth:`Toolpath.position` interpolates inside that -- so the beam
centre can be asked for at *any* time, including the ``t + dt`` half step Heun
evaluates. Nothing is tabulated per time step, so the path is independent of the
solver's ``dt``.

Four patterns, the ones in the sketch this was written from:

    serpentine  one continuous boustrophedon; every turn stays lit
    raster      every track runs the same way, the return made with the laser off
    spiral      a rectangular spiral, wound from the outside in
    nested_l    right, then up -- one L per stroke, the return made off

``serpentine`` and ``spiral`` never switch off, so their whole duration deposits
energy. ``raster`` and ``nested_l`` spend part of theirs jumping, which is dead
time in which the plate does nothing but cool -- that dead time is the point of
having them, and how much of it there is depends on ``jump_speed``.

The unit system is the solver's: mm, s, mm/s.

    python simulation/toolpath.py --all --domain 20 20 --hatch 3
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


@dataclass
class Toolpath:
    """A polyline the beam follows, with the laser on over some of its segments.

    ``nodes`` is ``(nseg + 1, 2)`` in mm; ``on`` and ``speed`` are ``(nseg,)`` and
    describe the segment *between* consecutive nodes, so a path with four corners
    has three of each.
    """

    name: str
    nodes: np.ndarray  # (nseg+1, 2) mm
    on: np.ndarray  # (nseg,) bool -- is the laser firing along this segment
    speed: np.ndarray  # (nseg,) mm/s
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float).reshape(-1, 2)
        self.on = np.asarray(self.on, dtype=bool).ravel()
        self.speed = np.asarray(self.speed, dtype=float).ravel()

        nseg = len(self.nodes) - 1
        if nseg < 1:
            raise ValueError(f"{self.name}: a path needs at least two nodes")
        if not nseg == len(self.on) == len(self.speed):
            raise ValueError(
                f"{self.name}: {len(self.nodes)} nodes describe {nseg} segments, "
                f"but got {len(self.on)} on-flags and {len(self.speed)} speeds"
            )
        if not np.all(self.speed > 0.0):
            raise ValueError(f"{self.name}: every segment needs a positive speed")

        dx, dy = np.diff(self.nodes, axis=0).T
        self.length = np.hypot(dx, dy)  # (nseg,) mm
        self.t_nodes = np.concatenate([[0.0], np.cumsum(self.length / self.speed)])

    # ------------------------------------------------------------------ query

    @property
    def duration(self) -> float:
        """Seconds from the first node to the last. The scan is over after this."""
        return float(self.t_nodes[-1])

    @property
    def lit_time(self) -> float:
        return float((self.length[self.on] / self.speed[self.on]).sum())

    @property
    def lit_length(self) -> float:
        return float(self.length[self.on].sum())

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, y_min, x_max, y_max)`` of the nodes, in mm."""
        lo, hi = self.nodes.min(axis=0), self.nodes.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def position(self, t):
        """``(x, y, on)`` at time ``t``, which may be a scalar or an array.

        Before ``t = 0`` and after :attr:`duration` the head is held at the
        nearest end of the path with the laser off, so a solver run longer than
        the scan simply lets the plate cool where the scan left it, and one
        shorter than the scan stops part-way through it. Neither is an error --
        it is the caller's business how long to integrate for.
        """
        t = np.asarray(t, dtype=float)
        held = np.clip(t, 0.0, self.duration)

        i = np.clip(
            np.searchsorted(self.t_nodes, held, side="right") - 1, 0, len(self.on) - 1
        )
        span = self.t_nodes[i + 1] - self.t_nodes[i]
        frac = np.where(span > 0.0, (held - self.t_nodes[i]) / np.where(span > 0.0, span, 1.0), 0.0)
        point = self.nodes[i] + frac[..., None] * (self.nodes[i + 1] - self.nodes[i])

        # The node times are a cumulative sum of lengths over speeds, so the last
        # of them misses the exact duration by an ulp or two -- 9.8 s of scan
        # arrives as 9.799999999999999. A caller that steps to the duration it was
        # told would then find the laser already off for its final step. A
        # nanosecond of slack costs nothing physical and removes the artefact.
        tol = 1e-9 * max(self.duration, 1.0)
        firing = self.on[i] & (t >= -tol) & (t <= self.duration + tol)
        return point[..., 0], point[..., 1], firing

    def segments(self) -> np.ndarray:
        """``(nseg, 2, 2)`` -- each segment as its two endpoints, for plotting."""
        return np.stack([self.nodes[:-1], self.nodes[1:]], axis=1)

    def segment_times(self) -> np.ndarray:
        """``(nseg,)`` -- the mid-time of each segment, for colouring it by time."""
        return 0.5 * (self.t_nodes[:-1] + self.t_nodes[1:])

    # -------------------------------------------------------------------- i/o

    def to_dict(self) -> dict:
        """The form that goes into a dataset's ``config.json``.

        ``duration_s`` and ``lit_fraction`` are derived and ignored on the way
        back in; they are written because the file is read by people as often as
        by code, and recomputing them by hand to see whether a path is mostly
        scan or mostly jump is a waste of a reader's time.
        """
        return {
            "name": self.name,
            "duration_s": round(self.duration, 9),
            "lit_fraction": round(self.lit_time / self.duration, 4),
            "lit_length_mm": round(self.lit_length, 6),
            "meta": self.meta,
            "nodes_mm": np.round(self.nodes, 9).tolist(),
            "on": self.on.tolist(),
            "speed_mm_s": np.round(self.speed, 9).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Toolpath":
        return cls(
            name=d["name"],
            nodes=np.asarray(d["nodes_mm"], dtype=float),
            on=np.asarray(d["on"], dtype=bool),
            speed=np.asarray(d["speed_mm_s"], dtype=float),
            meta=d.get("meta", {}),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: Path) -> "Toolpath":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:  # noqa: D105 -- one line in a listing beats a dataclass dump
        x0, y0, x1, y1 = self.bounds
        return (
            f"<Toolpath {self.name}: {len(self.on)} segments, {self.duration:.3f} s, "
            f"{100 * self.lit_time / self.duration:.0f}% lit, "
            f"[{x0:g}, {y0:g}] to [{x1:g}, {y1:g}] mm>"
        )


# -------------------------------------------------------------- straight pass


def straight_pass(start, speed: float, total_t: float) -> Toolpath:
    """One pass along ``x`` at constant speed -- the scan the solver began with.

    Written as a two-node toolpath rather than kept as a separate branch in the
    source term, so there is one way the beam is placed and the old behaviour is a
    path like any other. Over ``[0, total_t]`` it is ``x0 + speed*t`` to the
    floating-point bit.
    """
    x0, y0 = float(start[0]), float(start[1])
    return Toolpath(
        "straight",
        [[x0, y0], [x0 + speed * total_t, y0]],
        [True],
        [speed],
        {
            "pattern": "straight",
            "note": "one pass along x at constant speed -- the solver's original scan",
            "speed_mm_s": float(speed),
            "start_mm": [x0, y0],
        },
    )


def from_beam(beam: dict, total_t: float) -> Toolpath:
    """The path a dataset was scanned with, however its ``config.json`` puts it.

    A run made before this module existed records its beam as four scalars, which
    could only ever describe a straight pass. Those come back as the two-node path
    that describes one, so a reader gets a :class:`Toolpath` either way and never
    has to know which era the dataset is from. ``total_t`` is consulted only for
    them -- a stored path carries its own duration.
    """
    if "toolpath" in beam:
        return Toolpath.from_dict(beam["toolpath"])
    return straight_pass(
        (beam["start_x_mm"], beam["y_mm"]), beam["scan_speed_mm_s"], total_t
    )


# --------------------------------------------------------------------- builder


class _Poly:
    """Accumulate a polyline, dropping the zero-length moves the patterns emit.

    Every pattern below is written as "go here, then here", including the first
    move of each stroke, which for the first stroke lands on the node the path
    already starts at. Filtering those out here keeps the pattern loops free of
    the ``if first:`` branch that would otherwise appear in all four of them, and
    a zero-length segment would divide by its own length downstream anyway.
    """

    def __init__(self, start) -> None:
        self.nodes = [np.asarray(start, dtype=float)]
        self.on: list[bool] = []
        self.speed: list[float] = []

    def to(self, point, *, on: bool, speed: float) -> "_Poly":
        point = np.asarray(point, dtype=float)
        if np.allclose(point, self.nodes[-1]):
            return self
        self.nodes.append(point)
        self.on.append(on)
        self.speed.append(speed)
        return self

    def build(self, name: str, meta: dict) -> Toolpath:
        return Toolpath(name, np.array(self.nodes), np.array(self.on), np.array(self.speed), meta)


def _tracks(lo: float, hi: float, hatch: float) -> np.ndarray:
    """Track positions spanning ``[lo, hi]``, as near ``hatch`` apart as fits evenly.

    A spacing that does not divide the span leaves a strip at one edge either
    unscanned or scanned twice, and which edge that is becomes an arbitrary
    property of the pattern rather than a decision anybody made. Spreading the
    tracks evenly instead moves the discrepancy into the spacing, where it is one
    number and it is reported (``hatch_actual_mm``).
    """
    if hi <= lo:
        raise ValueError(f"empty span [{lo}, {hi}]")
    n = max(2, int(round((hi - lo) / hatch)) + 1)
    return np.linspace(lo, hi, n)


def _meta(pattern: str, bbox, hatch: float, actual: float, speed: float,
          jump_speed: float, tracks: int, note: str) -> dict:
    x0, y0, x1, y1 = bbox
    return {
        "pattern": pattern,
        "note": note,
        "scan_area_mm": [round(float(v), 9) for v in (x0, y0, x1, y1)],
        "hatch_requested_mm": float(hatch),
        "hatch_actual_mm": round(float(actual), 9),
        "speed_mm_s": float(speed),
        "jump_speed_mm_s": float(jump_speed),
        "tracks": int(tracks),
    }


# -------------------------------------------------------------------- patterns


def serpentine(bbox, hatch: float, speed: float, jump_speed: float, axis: str = "x") -> Toolpath:
    """Sketch (1): a boustrophedon that never lifts.

    Each track reverses the one before it and the cross-over to the next track
    stays lit, so the path is one unbroken lit stroke from the first node to the
    last. Every point on a track therefore has a neighbouring track that was laid
    either just before it or a full track-time ago, depending on which end of the
    plate it sits at -- the asymmetry a single straight pass cannot produce.

    ``jump_speed`` is accepted and unused: this pattern has nothing to jump.
    """
    x0, y0, x1, y1 = bbox
    if axis == "x":
        rows = _tracks(y0, y1, hatch)
        poly = _Poly((x0, rows[0]))
        for j, y in enumerate(rows):
            near, far = (x0, x1) if j % 2 == 0 else (x1, x0)
            poly.to((near, y), on=True, speed=speed)  # the cross-over from the track below
            poly.to((far, y), on=True, speed=speed)
        count = len(rows)
        actual = float(rows[1] - rows[0])
    else:
        cols = _tracks(x0, x1, hatch)
        poly = _Poly((cols[0], y0))
        for j, x in enumerate(cols):
            near, far = (y0, y1) if j % 2 == 0 else (y1, y0)
            poly.to((x, near), on=True, speed=speed)
            poly.to((x, far), on=True, speed=speed)
        count = len(cols)
        actual = float(cols[1] - cols[0])

    return poly.build(
        "serpentine",
        _meta("serpentine", bbox, hatch, actual, speed, jump_speed, count,
              f"continuous boustrophedon along {axis}; the laser never switches off"),
    )


def raster(bbox, hatch: float, speed: float, jump_speed: float, axis: str = "y") -> Toolpath:
    """Sketch (2): every track runs the same way, and the return is made dark.

    The dashed strokes in the sketch are the return: the head travels back to the
    start of the next track with the laser off, at ``jump_speed``. Unlike the
    serpentine, every track is laid in the same direction and against the same
    thermal background, and the plate gets the jump's duration to cool between
    them -- so the two patterns differ in the one variable, direction reversal,
    plus the dwell that dark travel buys.
    """
    x0, y0, x1, y1 = bbox
    if axis == "y":  # tracks run down, as drawn
        cols = _tracks(x0, x1, hatch)
        poly = _Poly((cols[0], y1))
        for x in cols:
            poly.to((x, y1), on=False, speed=jump_speed)
            poly.to((x, y0), on=True, speed=speed)
        count, actual = len(cols), float(cols[1] - cols[0])
    else:
        rows = _tracks(y0, y1, hatch)
        poly = _Poly((x0, rows[0]))
        for y in rows:
            poly.to((x0, y), on=False, speed=jump_speed)
            poly.to((x1, y), on=True, speed=speed)
        count, actual = len(rows), float(rows[1] - rows[0])

    return poly.build(
        "raster",
        _meta("raster", bbox, hatch, actual, speed, jump_speed, count,
              f"unidirectional along {axis}; the return between tracks is made with the "
              "laser off"),
    )


def spiral(bbox, hatch: float, speed: float, jump_speed: float,
           direction: str = "inward") -> Toolpath:
    """Sketch (3): a rectangular spiral, wound from the outside in.

    Written as rings that close by stepping ``hatch`` inwards on the last side
    rather than four separate rectangles, so the whole thing is one lit stroke
    with no jumps. What makes it worth having is that the beam returns to the
    neighbourhood of its own trail once per revolution, at an interval that
    shortens as the rings shrink -- an accumulation the open patterns never see.

    ``direction="outward"`` runs the same geometry backwards, unwinding from the
    middle. ``jump_speed`` is accepted and unused.
    """
    x0, y0, x1, y1 = bbox
    left, bottom, right, top = x0, y0, x1, y1

    corners = [(left, bottom)]
    while right - left > hatch and top - bottom > hatch:
        corners += [(right, bottom), (right, top), (left, top)]
        bottom += hatch  # come down the left side one hatch short of where we started
        corners.append((left, bottom))
        left += hatch
        right -= hatch
        top -= hatch
    rings = len(corners) // 4

    # Whatever rectangle is left in the middle is thinner than one hatch in at
    # least one direction, so it is a stub rather than a ring: run its length and
    # stop, instead of spiralling inside something with no room to spiral in.
    corners.append((right, bottom))
    if top - bottom > 1e-9:
        corners.append((right, top))

    if direction == "outward":
        corners = corners[::-1]

    poly = _Poly(corners[0])
    for point in corners[1:]:
        poly.to(point, on=True, speed=speed)

    return poly.build(
        "spiral",
        _meta("spiral", bbox, hatch, hatch, speed, jump_speed, rings,
              f"rectangular spiral wound {direction}; the laser never switches off. "
              "'tracks' counts complete revolutions"),
    )


def nested_l(bbox, hatch: float, speed: float, jump_speed: float) -> Toolpath:
    """Sketch (4): right, then up -- one L per stroke, the return made dark.

    Stroke ``i`` starts on the left edge at ``y1 - d``, runs right to ``x0 + d``,
    turns and runs up to the top edge; then the laser goes off and the head
    returns to the left edge for the next, longer L. The Ls are therefore nested
    about the upper-left corner, each one ``hatch`` further out than the last, and
    together they cover the square that corner can reach -- the horizontals fill
    the triangle below the diagonal and the verticals fill the one above it.

    A rectangular scan area is reached only as far as its shorter side allows,
    which is what nesting about a corner means; the covered square is reported in
    the metadata as ``reach_mm``. Each stroke also carries a 90-degree turn
    mid-track, which none of the other three patterns has: the beam crosses its
    own thermal gradient at right angles rather than running along it.
    """
    x0, y0, x1, y1 = bbox
    reach = min(x1 - x0, y1 - y0)
    offsets = _tracks(hatch, reach, hatch)

    poly = _Poly((x0, y1 - offsets[0]))
    for d in offsets:
        poly.to((x0, y1 - d), on=False, speed=jump_speed)  # back for the next stroke
        poly.to((x0 + d, y1 - d), on=True, speed=speed)  # right
        poly.to((x0 + d, y1), on=True, speed=speed)  # up

    meta = _meta("nested_l", bbox, hatch, float(offsets[1] - offsets[0]), speed,
                 jump_speed, len(offsets),
                 "Ls nested about the upper-left corner: right then up, the return "
                 "between strokes made with the laser off")
    meta["reach_mm"] = round(float(reach), 9)
    return poly.build("nested_l", meta)


PATTERNS = {
    "serpentine": serpentine,
    "raster": raster,
    "spiral": spiral,
    "nested_l": nested_l,
}


def scan_area(domain, margin: float) -> tuple[float, float, float, float]:
    """The rectangle the tracks live in: the plate's top face, inset by ``margin``.

    The beam is 1.5 mm across at 1/e^2 and the four sides lose heat by convection
    and radiation, so a track laid on the edge is both clipped and cooled from the
    side -- neither of which is a property of the scan pattern. Insetting keeps the
    difference between two patterns a difference between the patterns.
    """
    width, height = float(domain[0]), float(domain[1])
    if 2 * margin >= min(width, height):
        raise SystemExit(
            f"margin {margin} mm leaves nothing to scan in a {width} x {height} mm domain"
        )
    return margin, margin, width - margin, height - margin


def build(pattern: str, domain, hatch: float, speed: float, jump_speed: float,
          margin: float) -> Toolpath:
    """One named pattern, on ``domain`` inset by ``margin``."""
    if pattern not in PATTERNS:
        raise SystemExit(f"unknown pattern {pattern!r}; have {', '.join(PATTERNS)}")
    bbox = scan_area(domain, margin)
    path = PATTERNS[pattern](bbox, hatch, speed, jump_speed)
    path.meta["domain_mm"] = [float(domain[0]), float(domain[1])]
    path.meta["margin_mm"] = float(margin)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pattern", choices=list(PATTERNS), default="serpentine")
    ap.add_argument("--all", action="store_true", help="write every pattern")
    ap.add_argument(
        "--domain", type=float, nargs=2, default=[20.0, 20.0], metavar=("W", "H"),
        help="the plate's top face in mm. heat_torch.py's own domain is 40 x 10, "
             "which is too narrow for these patterns to mean much (default: 20 20)",
    )
    ap.add_argument("--margin", type=float, default=3.0,
                    help="inset from the plate edge, mm (default: 3.0 = 2 beam radii)")
    ap.add_argument("--hatch", type=float, default=3.0,
                    help="spacing between tracks, mm (default: 3.0 = one beam width)")
    ap.add_argument("--speed", type=float, default=10.0,
                    help="scan speed, mm/s (default: 10.0, the solver's VEL)")
    ap.add_argument("--jump-speed", type=float, default=30.0,
                    help="travel speed while the laser is off, mm/s (default: 30.0)")
    ap.add_argument("--outdir", type=Path, default=REPO / "simulation" / "toolpaths",
                    help="where the .json files go")
    a = ap.parse_args()

    wanted = list(PATTERNS) if a.all else [a.pattern]
    for name in wanted:
        path = build(name, a.domain, a.hatch, a.speed, a.jump_speed, a.margin)
        out = path.save(a.outdir / f"{name}.json")
        print(
            f"{name:11s} {len(path.on):4d} segments  {path.duration:7.3f} s  "
            f"{100 * path.lit_time / path.duration:3.0f}% lit  "
            f"{path.lit_length:7.1f} mm lit  ->  {out}"
        )
