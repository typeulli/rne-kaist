"""A flat gallery containing each model's two latest visualisations.

Each run renders its figures into ``archive/<entry>/figures/`` and leaves them
there as the historical record. The top-level ``figures/`` is only a current view:
one ``<model>_field.png`` and one ``<model>_scanline.png`` from that model's newest
archive entry. New runs overwrite those two copies.

The mirror is derived and never authoritative. ``archive/`` is the record; this is
a view built from it, and it can be deleted and rebuilt at any time with
``python -m share.figures``. Comparisons, ablations, and other composed images
belong under ``reports/`` instead.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from share.registry import available

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "archive"
FIGURES = REPO / "figures"
VIEWS = ("field", "scanline")

# New archive entries are <stamp>_<model>_<minP>_<maxP>_<spacing>[-<tag>].
# Older entries put <model> before <stamp>; keep accepting both so the gallery remains
# rebuildable without renaming historical records. See share.archiving._name.
_STAMP = re.compile(r"\d{8}-\d{6}")


def _identity(entry_name: str) -> tuple[str, str | None, str]:
    """``(model, tag, stamp)`` pulled back out of an archive entry's name.

    New entries lead with the stamp and older entries lead with the model. The tag
    -- which may itself contain hyphens (``lbfgs-wide``) -- is whatever trails the
    spacing after its ``-``. A hand-named entry with no recognisable stamp yields
    an empty stamp, which :func:`latest_per_model` treats as not-a-run.
    """
    fields = entry_name.split("_")
    stamp_index = next(
        (index for index, field in enumerate(fields) if _STAMP.fullmatch(field)),
        None,
    )
    if stamp_index is None:
        return fields[0], None, ""
    stamp = fields[stamp_index]
    model = fields[1] if stamp_index == 0 and len(fields) > 1 else fields[0]
    tail = fields[-1]  # <spacing>[-<tag>]
    tag = tail.split("-", 1)[1] if "-" in tail else None
    return model, tag, stamp


def _source_model(entry_name: str) -> str:
    """The actual model behind an archive entry, collapsing experiment prefixes."""
    archive_model, _tag, _stamp = _identity(entry_name)
    known = available()
    if archive_model in known:
        return archive_model
    for model in known:
        if archive_model.startswith(f"typeulli-{model}-lbfgs-"):
            return model
    return archive_model


def _view_source(source: Path, view: str) -> Path | None:
    """Find a canonical view, including the older DeepONet filenames."""
    exact = source / f"{view}.png"
    if exact.is_file():
        return exact
    legacy = sorted(source.glob("*_top.png" if view == "field" else "*_scanline.png"))
    return legacy[-1] if legacy else None


def publish(
    entry_dir: Path,
    gallery: Path = FIGURES,
    *,
    model: str | None = None,
) -> list[Path]:
    """Replace one model's two gallery images from an archive entry.

    An entry that has rendered nothing contributes nothing and is not an error.
    """
    source = Path(entry_dir) / "figures"
    if not source.is_dir():
        return []

    model = model or _source_model(Path(entry_dir).name)
    gallery.mkdir(parents=True, exist_ok=True)
    destinations = {view: gallery / f"{model}_{view}.png" for view in VIEWS}
    for destination in destinations.values():
        destination.unlink(missing_ok=True)

    written = []
    for view, destination in destinations.items():
        figure = _view_source(source, view)
        if figure is None:
            continue
        shutil.copyfile(figure, destination)
        written.append(destination)
    return written


def _entries(root: Path) -> list[Path]:
    """Every archive subdirectory whose name parses as a run."""
    if not root.is_dir():
        return []
    return sorted(
        entry
        for entry in root.iterdir()
        if entry.is_dir() and _identity(entry.name)[2]
    )


def latest_per_model(root: Path = ARCHIVE) -> list[Path]:
    """The newest archive entry for each source model."""
    best: dict[str, tuple[str, Path]] = {}
    for entry in _entries(root):
        model, stamp = _source_model(entry.name), _identity(entry.name)[2]
        if model not in best or stamp > best[model][0]:
            best[model] = (stamp, entry)
    return [entry for _model, (_stamp, entry) in sorted(best.items())]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m share.figures", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--archive", type=Path, default=ARCHIVE,
                        help="where the runs are (default: archive/)")
    parser.add_argument("--into", type=Path, default=FIGURES,
                        help="where the gallery goes (default: figures/)")
    args = parser.parse_args(argv)

    entries = latest_per_model(args.archive)
    if not entries:
        print(f"[figures] no runs found under {args.archive}")
        return

    args.into.mkdir(parents=True, exist_ok=True)
    for stale in args.into.glob("*.png"):
        stale.unlink()

    total = 0
    for entry in entries:
        for figure in publish(entry, args.into):
            print(f"[figures] {figure.name}")
            total += 1

    into = args.into.relative_to(REPO) if args.into.is_relative_to(REPO) else args.into
    print(f"[figures] {total} figure(s) from {len(entries)} run(s) in {into}/")


if __name__ == "__main__":
    main()
