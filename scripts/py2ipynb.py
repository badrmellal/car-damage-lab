#!/usr/bin/env python3
"""Convert `# %%` percent-format .py files into .ipynb.

The .py files are the source of truth: they diff cleanly in git, and VS Code /
Cursor already open them as notebooks. Run this to get real .ipynb files for
JupyterLab.

    python scripts/py2ipynb.py notebooks/*.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def split_cells(text: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []
    kind, buf = "code", []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# %%"):
            if buf:
                cells.append((kind, "\n".join(buf).strip("\n")))
            kind = "markdown" if "[markdown]" in stripped else "code"
            buf = []
            continue
        buf.append(line)
    if buf:
        cells.append((kind, "\n".join(buf).strip("\n")))
    return [(k, s) for k, s in cells if s.strip()]


def strip_md(src: str) -> str:
    out = []
    for line in src.splitlines():
        s = line.lstrip()
        out.append(s[2:] if s.startswith("# ") else ("" if s == "#" else line))
    return "\n".join(out)


def to_notebook(path: Path) -> Path:
    cells = []
    for kind, src in split_cells(path.read_text()):
        if kind == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": strip_md(src).splitlines(keepends=True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": src.splitlines(keepends=True)})
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = path.with_suffix(".ipynb")
    out.write_text(json.dumps(nb, indent=1))
    return out


def has_outputs(nb_path: Path) -> bool:
    try:
        nb = json.loads(nb_path.read_text())
    except Exception:
        return False
    return any(c.get("outputs") or c.get("execution_count") for c in nb.get("cells", []))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv

    targets = [Path(a) for a in args] or sorted(Path("notebooks").glob("*.py"))
    for p in targets:
        out = p.with_suffix(".ipynb")
        # Regenerating clobbers executed outputs, and an epoch of DETR is hours.
        # Refuse when the .ipynb has results in it and the .py has not changed
        # since -- naming the file explicitly, or --force, overrides.
        if (
            not force
            and not args
            and out.exists()
            and has_outputs(out)
            and out.stat().st_mtime > p.stat().st_mtime
        ):
            print(f"{out}  SKIPPED (has outputs, newer than the .py) -- pass it by name or --force")
            continue
        print(f"{p} -> {to_notebook(p)}  ({len(split_cells(p.read_text()))} cells)")
