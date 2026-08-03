"""The header that says which run a figure came from, and under what settings.

A scan line drawn from a padded run and one drawn from an unpadded run are the same
picture with different numbers in it, and this repository has already produced folders
full of figures that had to be told apart by their filenames -- which then had to be
kept in step by hand, and were not. So every figure carries its own provenance now:
the model on the first line, the settings that produced it on the second.

The settings come from the archive entry's ``config.json``, which is written by
``archiving.finalise`` and sits beside the checkpoint. :func:`find` locates it from
either, so a figure re-rendered months later from a bare ``--checkpoint`` path is
labelled as fully as one drawn at training time. When there is no config to be found
the header degrades to the model name and whatever the caller knows, rather than
inventing anything.

The layout engine is told to reserve the space first, so the header can never grow
into the axes -- it is a caption on the figure, not a title inside it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

INK = "#52514e"

# Roughly the height the two lines occupy, in inches. Converted to a figure fraction
# per call, because these figures range from 4 inches tall to 20.
HEADER_INCHES = 0.46


def find(source: Path | str | None) -> dict | None:
    """The ``config.json`` for a checkpoint path, an archive entry, or nothing.

    Archive entries put ``config.json`` beside ``checkpoint.pt``, so either path
    finds it. Returns None rather than raising: a missing or unreadable config
    should cost a figure its settings line, not its render.
    """
    if source is None:
        return None
    path = Path(source)
    for candidate in (path / "config.json", path.parent / "config.json"):
        try:
            if candidate.is_file():
                return json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return None


def _widths(hidden: Any) -> str | None:
    """``[256, 256, 256, 256]`` as ``256x4``, uneven stacks spelled out."""
    if not isinstance(hidden, (list, tuple)) or not hidden:
        return None
    if len(set(hidden)) == 1:
        return f"{hidden[0]}x{len(hidden)}"
    return "-".join(str(width) for width in hidden)


def options(config: dict | None) -> str:
    """The settings line: everything that distinguishes one run from another.

    Ordered by how often it is the thing being varied, not by how the parser
    declares it. Keys that are absent are skipped, so a legacy config and a current
    one both produce a sensible line rather than a row of ``None``.
    """
    if not config:
        return ""
    parts: list[str] = []

    if config.get("seed") is not None:
        parts.append(f"seed {config['seed']}")

    excluded = int(config.get("exclude") or 0)
    if config.get("exclude_t0"):  # the old flag, before --exclude took a count
        excluded = max(excluded, 1)
    if excluded:
        parts.append(f"exclude {excluded} step" + ("s" if excluded > 1 else ""))

    if config.get("pad_y_to_index") is not None:
        parts.append(f"pad y to {config['pad_y_to_index']}")

    widths = _widths(config.get("hidden"))
    if widths:
        parts.append(widths)
    if config.get("activation"):
        parts.append(str(config["activation"]))

    if config.get("optimizer"):
        optimiser = str(config["optimizer"])
        if config.get("lr"):
            optimiser += f" lr {config['lr']:g}"
        parts.append(optimiser)

    if config.get("iterations"):
        parts.append(f"{config['iterations']:,} iters")
    elif config.get("epochs") and config.get("steps_per_epoch"):
        parts.append(f"{config['epochs']}x{config['steps_per_epoch']:,} steps")

    # PINN runs live or die by these, and they have moved by four orders of
    # magnitude across this repository's history.
    if config.get("w_pde") is not None:
        parts.append(f"w_pde {config['w_pde']:g}")
    if config.get("physics_power"):
        parts.append(f"physics at {config['physics_power']:g} W")

    # Which points were held out, in whichever way this era of the code held them.
    if config.get("holdout"):
        parts.append(f"holdout {config['holdout']:g} W")
    elif config.get("training_power"):
        parts.append(f"trained on {config['training_power']:g} W only")
    elif config.get("val_fraction"):
        parts.append(f"val {float(config['val_fraction']) * 100:g}% of rows")

    return "  ·  ".join(parts)


def headline(model_name: str, config: dict | None = None, tag: str | None = None) -> str:
    """``cmlp -- seed42-pady60-no-t0``: the model, and the label the run was filed under."""
    label = tag if tag is not None else (config or {}).get("tag")
    return f"{model_name}  --  {label}" if label else model_name


def stamp(
    figure,
    model_name: str,
    config: dict | None = None,
    subject: str | None = None,
    tag: str | None = None,
) -> None:
    """Write the header into the top-left corner, reserving its space first.

    ``subject`` is what the figure is *of* -- the power, the cut, the snapshot --
    and joins the settings on the second line. It is the caller's, because only the
    caller knows what it drew.
    """
    detail = "  ·  ".join(part for part in (subject, options(config)) if part)

    # Reserve the strip before anything is placed in it. Without this the axes are
    # laid out over the full height and the header lands on top of them.
    engine = figure.get_layout_engine()
    height = HEADER_INCHES / max(float(figure.get_figheight()), 1.0)
    if engine is not None and hasattr(engine, "set"):
        try:
            engine.set(rect=(0.0, 0.0, 1.0, 1.0 - height))
        except (TypeError, ValueError):  # a layout engine that takes no rect
            pass
    else:
        figure.subplots_adjust(top=1.0 - height)

    figure.text(
        0.007, 0.997, headline(model_name, config, tag),
        ha="left", va="top", fontsize=14, fontweight="bold",
    )
    if detail:
        figure.text(
            0.007, 0.997 - height * 0.52, detail,
            ha="left", va="top", fontsize=8.5, color=INK,
        )
