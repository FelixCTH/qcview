"""CFOUR (and ACES II style) output.

Geometries: every "Coordinates (in bohr)" table printed by xjoda (dummy atoms with atomic
number 0 are dropped). In an optimisation each table is one cycle; after "Convergence
criterion satisfied" the last geometry is the converged one. Energies: the last of
E(SCF)= / Total MP2 energy / CCSD / CCSD(T) / ... printed for the geometry (highest level).
Charge and multiplicity from the CFOUR control parameter table.
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Job, Molecule, ffloat, finish, stem
from ..elements import SYMBOLS
from .mopac import FrameList

_BANNER = re.compile(r"CFOUR Coupled-Cluster techniques for Computational Chemistry|"
                     r"ACES2: Advanced Concepts in Electronic Structure|--invoking executable xjoda")
_VERSION = re.compile(r"^\s*[Vv]ersion\s+(\S+)\s*$")
_ENERGIES = [
    re.compile(r"^\s*E\(SCF\)\s*=\s*(-?\d+\.\d+)"),
    re.compile(r"^\s*Total (?:MP2|MP3|MP4|MBPT\(2\)|SCS-MP2) energy\s*=\s*(-?\d+\.\d+)", re.I),
    re.compile(r"^\s*(?:CCSD|CCSD\(T\)|CCSDT|CCSDT\(Q\)|CCSDT-\d|CC2|CC3|QCISD|QCISD\(T\)|CCD|BCCD|"
               r"BCCD\(T\)|CCSD\[T\]|CCSD\+T\(CCSD\)|CCSDT\[Q\]|CCSDTQ|EOM-CCSD|LCCSD|LCCD|CEPA\(0\))"
               r"\s+energy\s+(-?\d+\.\d+)\s*$", re.I),
    re.compile(r"^\s*Total (?:CCSD|CCSD\(T\)|CCSDT|CCSDT\(Q\)) energy\s*[=:]?\s*(-?\d+\.\d+)", re.I),
]
_PARAM = re.compile(r"^\s*(CHARGE|MULTIPLICTY|MULTIPLICITY|CALCLEVEL|BASIS|REFERENCE|DERIV_LEV|VIBRATION|"
                    r"GEO_METHOD)\s+\w+\s+(\S+)")


def _detect(head, name):
    return 100 if _BANNER.search(head) else 0


def _coord_table(lines, i):
    """'Z-matrix  Atomic  Coordinates (in bohr)' table: Symbol Number X Y Z."""
    n = len(lines)
    i += 1
    for _ in range(3):  # 'Symbol Number X Y Z' header and dashed rule
        if i < n and (lines[i].strip().startswith("Symbol") or set(lines[i].strip()) <= {"-"}):
            i += 1
    symbols, coords = [], []
    while i < n:
        parts = lines[i].split()
        if len(parts) < 5 or not parts[1].isdigit():
            break
        try:
            xyz = [ffloat(v) * BOHR_TO_ANGSTROM for v in parts[2:5]]
        except ValueError:
            break
        z = int(parts[1])
        if 0 < z < len(SYMBOLS):
            symbols.append(SYMBOLS[z])
            coords.append(xyz)
        i += 1
    return Molecule(symbols, coords), i


@reader("cfour", "CFOUR output", (".out", ".log"), _detect)
def parse_cfour(text, name="cfour.out"):
    lines = text.splitlines()
    frames = FrameList()
    version = ""
    params = {}
    converged = False
    optimisation = False
    echo = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not version and i < 200:
            m = _VERSION.match(line)
            if m:
                version = m.group(1)
        if "Coordinates (in bohr)" in line:
            mol, i = _coord_table(lines, i)
            frames.add(mol, kind="geometry")
            continue
        s = line.strip()
        if s == "Input from ZMAT file" and not echo:
            j = i + 1
            if j < n and set(lines[j].strip()) == {"-"}:
                j += 1
            while j < n and not (lines[j].strip() and set(lines[j].strip()) == {"-"}):
                echo.append(lines[j].rstrip()[1:] if lines[j].startswith(" ") else lines[j].rstrip())
                j += 1
            while echo and not echo[-1].strip():
                echo.pop()
            i = j + 1
            continue
        if s.startswith("Optimization cycle") or s.startswith("JODA beginning optimization cycle"):
            optimisation = True
        elif "Convergence criterion satisfied" in s or s.startswith("Final ZMATnew file"):
            converged = optimisation = True
        else:
            m = _PARAM.match(line)
            if m and m.group(1) not in params:
                params[m.group(1)] = m.group(2)
            else:
                for rx in _ENERGIES:
                    m = rx.match(line)
                    if m:
                        frames.set_energy(ffloat(m.group(1)))
                        break
        i += 1

    fl = frames.frames
    if optimisation:
        for k, f in enumerate(fl, 1):
            f.kind, f.cycle = "opt-cycle", k
        if converged and fl:
            fl[-1].kind, fl[-1].cycle = "final", None
    elif len(fl) > 1:
        for k, f in enumerate(fl, 1):
            f.kind, f.cycle = "frame", k

    def as_int(key):
        try:
            return int(params[key])
        except (KeyError, ValueError):
            return None

    charge = as_int("CHARGE")
    mult = as_int("MULTIPLICTY") or as_int("MULTIPLICITY")
    route = " ".join(x for x in (params.get("REFERENCE"), params.get("CALCLEVEL"), params.get("BASIS")) if x) or None
    title = next((e.strip() for e in echo if e.strip()), None)
    job = Job(stem(name), echo, charge, mult, converged, "cfour", route, title)
    program = f"CFOUR {version}" if version else "CFOUR"
    return finish(name, fl, [job], program, fmt="cfour")
