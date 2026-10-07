"""XYZ files, single or multi-frame (trajectories, xtbopt.log, Turbomole convergence.xyz)."""

from __future__ import annotations

import re

from . import reader
from ._common import Frame, Job, Molecule, ffloat, finish, stem, symbol

_ENERGY = re.compile(r"(?:energy|E)\s*[=:]?\s*(-?\d+\.\d+)", re.I)
_BARE_NUMBER = re.compile(r"^\s*(-?\d+\.\d+)\s*$")


def _detect(head, name):
    lines = head.splitlines()
    if len(lines) < 3:
        return 0
    try:
        n = int(lines[0].split()[0])
    except (ValueError, IndexError):
        return 0
    if n <= 0 or len(lines[0].split()) > 1 and not lines[0].split()[1].startswith("#"):
        return 0
    row = lines[2].split()
    return 20 if len(row) >= 4 and row[0][0].isalpha() and all(_num(v) for v in row[1:4]) else 0


def _num(v):
    try:
        ffloat(v)
        return True
    except ValueError:
        return False


@reader("xyz", "XYZ (single or multi-frame)", (".xyz", ".trj", ".log"), _detect)
def parse_xyz(text, name="molecule.xyz"):
    lines = text.splitlines()
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        try:
            count = int(lines[i].split()[0])
        except (ValueError, IndexError):
            if frames:  # trailing junk after valid frames
                break
            raise ValueError(f"line {i + 1}: expected an atom count") from None
        comment = lines[i + 1] if i + 1 < len(lines) else ""
        block = lines[i + 2:i + 2 + count]
        if len(block) < count:
            if frames:
                break
            raise ValueError("XYZ file ends in the middle of a frame")
        try:
            symbols = [symbol(b.split()[0]) for b in block]
            coords = [[ffloat(v) for v in b.split()[1:4]] for b in block]
        except (ValueError, IndexError):
            raise ValueError(f"line {i + 3}: bad atom line in XYZ frame") from None
        energy = None
        m = _ENERGY.search(comment) or _BARE_NUMBER.match(comment)
        if m:
            energy = float(m.group(1))
        frames.append(Frame(Molecule(symbols, coords), 0, len(frames) + 1, energy, "frame"))
        i += 2 + count
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    return finish(name, frames, [Job(stem(name))], "XYZ", fmt="xyz")
