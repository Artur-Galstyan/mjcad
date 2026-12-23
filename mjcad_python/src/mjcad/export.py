"""Write the chosen bodies of a part as .3mf, .step, .stl or a PDF drawing."""

import copy
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

from build123d import Compound, Mesher, export_step, export_stl

from mjcad import report
from mjcad.cad import labels

SUFFIXES = (".3mf", ".step", ".stp", ".stl", ".pdf")


def bodies(part: Any) -> dict[str, Any]:
    names = labels(part)
    return dict(zip(names, part.children, strict=True)) if names else {"part": part}


def write(
    part: Any, names: list[str], path: str, note: Callable[[str], None], project: str
) -> None:
    """Never changes `part`: Compound(children=...) would move its children away."""
    every = bodies(part)
    chosen = {n: every[n] for n in names}
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        report.make_report(chosen, path, note, project)
    elif suffix == ".3mf":
        mesher = Mesher()
        for shape in chosen.values():
            mesher.add_shape(shape)
        buf = io.BytesIO()  # Mesher.write rejects an upper-case suffix
        mesher.write_stream(buf, "3mf")
        Path(path).write_bytes(buf.getvalue())
    elif suffix == ".stl":
        if not export_stl(Compound(list(chosen.values())), path):
            raise RuntimeError("the STL writer failed")
    else:
        if chosen.keys() != every.keys():
            part = copy.copy(part)  # copies the children too
            part.children = [c for c in part.children if c.label in chosen]
        export_step(part, path)
