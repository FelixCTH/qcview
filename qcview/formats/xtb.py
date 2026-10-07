"""xtb (Grimme group) program output and its trajectory files.

* stdout of ``xtb mol.xyz --opt`` etc.: xtb does not echo the input coordinates nor the
  optimisation steps, only the "final structure:" block (xyz, Turbomole $coord or molfile,
  depending on the input format). Energy: "| TOTAL ENERGY ... Eh |" / ":: total energy".
  A single-point output therefore contains no geometry and cannot be shown.
* ``xtbopt.log`` / ``xtb.trj``: multi-frame XYZ whose comment lines read
  " energy: -5.07 gnorm: 0.01 xtb: 6.4.1 (...)": read with the xyz reader and labelled as
  optimisation cycles (or MD steps for .trj). This reader outranks the generic xyz reader
  for those files (40 vs 20+10).
* ``*.xtb`` "Gaussian 98" frequency files written by xtb (``g98.out``): normally claimed by
  the Gaussian reader; this reader is a low-priority fallback for their geometry.
"""

from __future__ import annotations

import os
import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, stem, symbol
from ..elements import SYMBOLS

_BANNER = re.compile(r"\|\s+x T B\s+\||\*\s*xtb version\s+\S+")
_VERSION = re.compile(r"\*\s*xtb version\s+(\S+)")
_TOTAL_E = re.compile(r"\|\s*TOTAL ENERGY\s+(-?\d+\.\d+)\s*Eh\s*\|")
_TOTAL_E2 = re.compile(r"::\s*total energy\s+(-?\d+\.\d+)\s*Eh")
_CHARGE = re.compile(r":\s*net charge\s+(-?\d+)\s*:")
_UHF = re.compile(r":\s*unpaired electrons\s+(\d+)\s*:")
_HAMILTONIAN = re.compile(r":\s*Hamiltonian\s+(\S+)\s*:")
_TRJ_COMMENT = re.compile(r"^\s*energy:\s*-?\d+\.\d+\s+gnorm:\s*\S+\s+xtb:", re.M)


def _detect_output(head, name):
    return 100 if _BANNER.search(head) else 0


def _final_structure(lines, i):
    """Geometry after 'final structure:' (xyz, $coord in Bohr, or V2000 molfile)."""
    n = len(lines)
    i += 1
    while i < n and (not lines[i].strip() or set(lines[i].strip()) == {"="}):
        i += 1
    if i >= n:
        return Molecule([], [])
    first = lines[i].strip()
    symbols, coords = [], []
    if first.startswith("$coord"):
        unit = 1.0 if "ang" in first.lower() else BOHR_TO_ANGSTROM
        i += 1
        while i < n and not lines[i].strip().startswith("$"):
            parts = lines[i].split()
            if len(parts) >= 4:
                coords.append([ffloat(v) * unit for v in parts[:3]])
                symbols.append(symbol(parts[3]))
            i += 1
        return Molecule(symbols, coords)
    if first.split()[0].isdigit() and len(first.split()) == 1:
        count = int(first)
        for row in lines[i + 2:i + 2 + count]:
            parts = row.split()
            coords.append([ffloat(v) for v in parts[1:4]])
            symbols.append(symbol(parts[0]))
        return Molecule(symbols, coords)
    # molfile: name, program line, comment, counts line "  3  2  0 ... V2000"
    for j in range(i, min(i + 5, n)):
        if "V2000" in lines[j]:
            count = int(lines[j][:3])
            for row in lines[j + 1:j + 1 + count]:
                parts = row.split()
                coords.append([ffloat(v) for v in parts[:3]])
                symbols.append(symbol(parts[3]))
            break
    return Molecule(symbols, coords)


@reader("xtb", "xtb output", (".out", ".log"), _detect_output)
def parse_xtb_output(text, name="xtb.out"):
    lines = text.splitlines()
    frames = []
    version = ""
    energy = None
    charge = mult = None
    method = None
    converged = False
    is_opt = False
    for k, line in enumerate(lines):
        if not version:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)
        if line.strip().startswith("final structure:"):
            mol = _final_structure(lines, k)
            if len(mol):
                frames.append(Frame(mol, 0, None, None, "final" if is_opt else "geometry"))
            continue
        m = _TOTAL_E.search(line) or _TOTAL_E2.search(line)
        if m:
            energy = float(m.group(1))
            if frames:
                frames[-1].energy = energy
            continue
        if "GEOMETRY OPTIMIZATION CONVERGED" in line:
            converged = is_opt = True
        elif "FAILED TO CONVERGE GEOMETRY OPTIMIZATION" in line:
            converged, is_opt = False, True
        elif re.search(r"\bANCopt\b|\bCYCLE\s+1\b|L-ANCopt|optimization log", line):
            is_opt = True
        elif charge is None and _CHARGE.search(line):
            charge = int(_CHARGE.search(line).group(1))
        elif mult is None and _UHF.search(line):
            mult = int(_UHF.search(line).group(1)) + 1
        elif method is None and _HAMILTONIAN.search(line):
            method = _HAMILTONIAN.search(line).group(1)
    if frames and frames[-1].energy is None:
        frames[-1].energy = energy
    if frames and (is_opt or converged):
        frames[-1].kind = "final"
    if not frames:
        raise ValueError("this xtb output contains no coordinates (xtb prints a geometry only "
                         "at the end of an optimisation); open the input or xtbopt.xyz instead")
    job = Job(stem(name), [], charge, mult, converged, "xtb", method)
    program = f"xtb {version}" if version else "xtb"
    return finish(name, frames, [job], program, fmt="xtb")


# ---------------------------------------------------------------- xtbopt.log / xtb.trj

def _detect_trajectory(head, name):
    return 40 if _TRJ_COMMENT.search(head) and re.match(r"^\s*\d+\s*$", head.split("\n", 1)[0]) else 0


@reader("xtb-trj", "xtb optimisation log / trajectory", (".log", ".trj"), _detect_trajectory)
def parse_xtb_trajectory(text, name="xtbopt.log"):
    from .xyz import parse_xyz

    doc = parse_xyz(text, name)
    m = re.search(r"xtb:\s*(\S+)", text[:2000])
    md = os.path.splitext(name)[1].lower() == ".trj"
    for k, f in enumerate(doc.frames, 1):
        f.kind, f.cycle = ("md" if md else "opt-cycle"), k
    doc.program = f"xtb {m.group(1)}" if m else "xtb"
    doc.format = "xtb-trj"
    for job in doc.jobs:
        job.program = "xtb"
    return doc


# ---------------------------------------------------------------- g98-style frequency file

def _detect_g98(head, name):
    return 30 if "generated by the xtb code" in head else 0


@reader("xtb-g98", "xtb Gaussian-98 style frequency file", (".xtb",), _detect_g98)
def parse_xtb_g98(text, name="g98.out"):
    lines = text.splitlines()
    frames = []
    for k, line in enumerate(lines):
        if "Standard orientation:" in line or "Input orientation:" in line:
            symbols, coords = [], []
            j = k + 5
            while j < len(lines):
                parts = lines[j].split()
                if len(parts) < 6 or not parts[0].isdigit():
                    break
                z = int(parts[1])
                symbols.append(SYMBOLS[z] if 0 < z < len(SYMBOLS) else "X")
                coords.append([ffloat(v) for v in parts[3:6]])
                j += 1
            frames.append(Frame(Molecule(symbols, coords), 0, None, None, "geometry"))
    return finish(name, frames, [Job(stem(name), program="xtb")], "xtb (Gaussian 98 format)",
                  fmt="xtb-g98")
