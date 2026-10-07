"""Priroda (D. N. Laikov) output.

Geometries: "Atomic Coordinates:" blocks (atomic number, x, y, z in Angstrom, terminated by
'#'), printed for the input structure, every optimisation step and the final structure.
Energies: "eng> E=" records. Charge / multiplicity from the run summary box.
"""

from __future__ import annotations

import re

from . import reader
from ._common import Job, Molecule, ffloat, finish, stem
from ..elements import SYMBOLS
from .mopac import FrameList

_BANNER = re.compile(r"^\s*(?:program\s+)?Priroda\b", re.I | re.M)
_VERSION = re.compile(r"Priroda\s+(?:version\s+)?([\w.]+(?:\s+\([\d.]+\))?)", re.I)
_ENERGY = re.compile(r"^\s*eng>\s*E=\s*(-?\d+\.\d+(?:[eEdD][-+]?\d+)?)")
_CHARGE = re.compile(r"\|\s*Charge of molecule\s+(-?\d+)")
_MULT = re.compile(r"\|\s*Spin multiplicity\s+(\d+)")
_METHOD = re.compile(r"\|\s*(?:Theoretical Method|Approximation to E\(xc\))\s+(\S+)")


def _detect(head, name):
    return 100 if _BANNER.search(head[:3000]) and "Atomic Coordinates" in head else 0


def _coords(lines, i):
    symbols, coords = [], []
    i += 1
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) < 4 or not parts[0].isdigit():
            break
        z = int(parts[0])
        try:
            xyz = [ffloat(v) for v in parts[1:4]]
        except ValueError:
            break
        if 0 < z < len(SYMBOLS):
            symbols.append(SYMBOLS[z])
            coords.append(xyz)
        i += 1
    return Molecule(symbols, coords), i


@reader("priroda", "Priroda output", (".out", ".log"), _detect)
def parse_priroda(text, name="priroda.out"):
    lines = text.splitlines()
    frames = FrameList()
    m = _VERSION.search(text[:2000])
    version = m.group(1) if m else ""
    charge = mult = None
    methods = []
    optimisation = converged = False
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.strip().startswith("Atomic Coordinates:"):
            mol, i = _coords(lines, i)
            frames.add(mol, kind="final" if converged else "geometry")
            continue
        m = _ENERGY.match(line)
        if m:
            frames.set_energy(ffloat(m.group(1)))
        elif "Geometry Optimization Step" in line:
            optimisation = True
        elif "OPTIMIZATION CONVERGED" in line:
            converged = True
        elif charge is None and _CHARGE.search(line):
            charge = int(_CHARGE.search(line).group(1))
        elif mult is None and _MULT.search(line):
            mult = int(_MULT.search(line).group(1))
        elif _METHOD.search(line) and len(methods) < 2:
            methods.append(_METHOD.search(line).group(1))
        i += 1
    fl = frames.frames
    if optimisation:
        k = 0
        for f in fl:
            if f.kind == "geometry":
                k += 1
                f.kind, f.cycle = "opt-cycle", k
        if converged and fl and fl[-1].kind != "final":
            fl[-1].kind, fl[-1].cycle = "final", None
    job = Job(stem(name), [], charge, mult, converged, "priroda", " ".join(methods) or None)
    program = f"Priroda {version}" if version else "Priroda"
    return finish(name, fl, [job], program, fmt="priroda")
