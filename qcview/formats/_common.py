"""Small helpers shared by the readers."""

from __future__ import annotations

import os
import re

from ..elements import SYMBOLS, normalize_symbol
from ..geometry import Molecule
from ..model import BOHR_TO_ANGSTROM, HARTREE_TO_EV, HARTREE_TO_KCAL, Document, Frame, Job

__all__ = [
    "BOHR_TO_ANGSTROM", "HARTREE_TO_EV", "HARTREE_TO_KCAL", "KCAL_TO_HARTREE", "EV_TO_HARTREE",
    "Document", "Frame", "Job", "Molecule",
    "ffloat", "is_float", "symbol", "stem", "lines_of", "frame_from_rows",
    "finish", "same_geometry",
]

KCAL_TO_HARTREE = 1.0 / HARTREE_TO_KCAL
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV

_FORTRAN_EXP = re.compile(r"(?<=\d)[dD](?=[-+]?\d)")


def ffloat(s) -> float:
    """float() that also accepts Fortran exponents (1.0D-03) and trailing junk like '1.0,'."""
    s = _FORTRAN_EXP.sub("e", s.strip().rstrip(",;"))
    return float(s)


def is_float(s) -> bool:
    try:
        ffloat(s)
        return True
    except ValueError:
        return False


def symbol(token) -> str:
    """Element symbol from a label ('C', 'CL', 'C12', 'Fe:', '6', '6.0', 'Bq' -> 'X')."""
    token = token.strip()
    try:
        z = int(round(float(token)))
        if token.replace(".", "", 1).isdigit() and 0 < z < len(SYMBOLS):
            return SYMBOLS[z]
    except ValueError:
        pass
    return normalize_symbol(token)


def stem(name) -> str:
    return os.path.splitext(os.path.basename(name))[0]


def lines_of(text) -> list:
    return text.splitlines()


def frame_from_rows(rows, sym_col, xyz_cols, unit=1.0):
    """Molecule from split rows: sym_col is the column with the label/atomic number,
    xyz_cols the three coordinate columns; unit multiplies coordinates (e.g. BOHR_TO_ANGSTROM)."""
    symbols, coords = [], []
    for parts in rows:
        symbols.append(symbol(parts[sym_col]))
        coords.append([ffloat(parts[c]) * unit for c in xyz_cols])
    return Molecule(symbols, coords)


def same_geometry(a: Molecule, b: Molecule, tol=1e-5) -> bool:
    return (a.symbols == b.symbols and
            all(abs(p - q) <= tol for u, v in zip(a.coords, b.coords) for p, q in zip(u, v)))


def finish(name, frames, jobs, program, warnings=None, fmt="") -> Document:
    """Validate and build a Document; raises ValueError when no geometry was found."""
    frames = [f for f in frames if len(f.molecule)]
    if not frames:
        raise ValueError(f"no atomic coordinates found in this {program or 'file'}")
    if not jobs:
        jobs = [Job(stem(name))]
    return Document(name, frames, jobs, program, list(warnings or []), fmt)
