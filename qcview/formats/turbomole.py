"""Turbomole: program output (dscf/ridft/grad/aoforce/ricc2/... and jobex job.last
concatenations), the ``coord`` file ($coord, Bohr) and the ``gradient`` file ($grad, one block
per optimisation cycle with the SCF energy).

The plain multi-frame ``convergence.xyz``/xyz trajectories are handled by the xyz reader.
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, stem, symbol
from .mopac import FrameList

_MODULE_BANNER = re.compile(r"^\s*(\w+)\s*\(.*\)\s*:\s*TURBOMOLE\b(.*)$", re.M)
_VERSION = re.compile(r"TURBOMOLE\s+(?:rev\.\s*)?(V[\w.\-]+)")
_TOTAL_E = re.compile(r"\|\s*total energy\s*=\s*(-?\d+\.\d+)\s*\|")
_FINAL_E = re.compile(r"^\s*\*?\s*Final\s+(\S+)\s+energy\s*:\s*(-?\d+\.\d+)", re.I)
_CONVERGED = re.compile(r"GEOMETRY\s+OPTIMIZATION\s+CONVERGED|CONVERGENCE\s+REACHED|"
                        r"THE\s+STRUCTURE\s+IS\s+CONVERGED|OPTIMIZATION\s+CONVERGED", re.I)


# ---------------------------------------------------------------- program output

def _detect_output(head, name):
    if _MODULE_BANNER.search(head) or "TURBOMOLE GmbH" in head:
        return 100
    return 0


def _coord_table(lines, i):
    """Rows after 'atomic coordinates   atom shells charge pseudo isotop' (Bohr):
    x y z symbol ... Returns (Molecule, nuclear charge sum or None, next index)."""
    symbols, coords = [], []
    zsum = 0.0
    i += 1
    n = len(lines)
    while i < n:
        parts = lines[i].split()
        if len(parts) < 4:
            break
        try:
            xyz = [ffloat(v) * BOHR_TO_ANGSTROM for v in parts[:3]]
        except ValueError:
            break
        if not parts[3][0].isalpha():
            break
        symbols.append(symbol(parts[3]))
        coords.append(xyz)
        if len(parts) >= 6:
            try:
                zsum += ffloat(parts[5])
            except ValueError:
                pass
        i += 1
    return Molecule(symbols, coords), zsum, i


def _charge_from_moments(lines, i):
    """'charge' row of the electrostatic moments: nuc elec -> total."""
    for j in range(i + 1, min(i + 5, len(lines))):
        parts = lines[j].split()
        if len(parts) == 3:
            try:
                return int(round(ffloat(parts[2])))
            except ValueError:
                return None
    return None


@reader("turbomole", "Turbomole output", (".out", ".log"), _detect_output)
def parse_turbomole_output(text, name="job.last"):
    lines = text.splitlines()
    frames = FrameList()
    modules = []
    version = ""
    charge = None
    mult = None
    converged = False
    method = None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        m = _MODULE_BANNER.match(line)
        if m:
            modules.append(m.group(1))
            if not version:
                mv = _VERSION.search(line)
                if mv:
                    version = mv.group(1)
        elif s.startswith("atomic coordinates") and "atom" in s and "charge" in s:
            mol, _, i = _coord_table(lines, i)
            frames.add(mol, kind="geometry")
            continue
        else:
            m = _TOTAL_E.search(line)
            if m:
                frames.set_energy(float(m.group(1)))
            else:
                m = _FINAL_E.match(line)
                if m:
                    frames.set_energy(float(m.group(2)))
                elif s == "charge" and charge is None:
                    charge = _charge_from_moments(lines, i)
                elif _CONVERGED.search(line):
                    converged = True
                elif (method is None and s.endswith(" functional") and len(s.split()) == 2
                      and s.split()[0].lower() not in ("density", "hybrid")):
                    method = s.split()[0]
        i += 1

    fl = frames.frames
    optimisation = len(fl) > 1 or any(mod in ("statpt", "relax") for mod in modules)
    if optimisation and len(fl) > 1:
        for k, f in enumerate(fl, 1):
            f.kind, f.cycle = "opt-cycle", k
        if converged:
            fl[-1].kind, fl[-1].cycle = "final", None
    if "mo occupation" in text and not re.search(r"\balpha\b|\bUHF\b", text, re.I):
        mult = 1  # closed-shell RHF/RKS run
    route = " ".join(x for x in (method, "/".join(dict.fromkeys(modules)) if modules else None) if x) or None
    job = Job(stem(name), [], charge, mult, converged, "turbomole", route)
    program = f"TURBOMOLE {version}" if version else "TURBOMOLE"
    return finish(name, fl, [job], program, fmt="turbomole")


# ---------------------------------------------------------------- coord file

_DATA_GROUP = re.compile(r"^\$(\w+)(.*)$")


def _coord_rows(lines, i, unit):
    symbols, coords = [], []
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        if s.startswith("$"):
            break
        parts = s.split()
        if len(parts) < 4:
            break
        try:
            xyz = [ffloat(v) * unit for v in parts[:3]]
        except ValueError:
            break
        symbols.append(symbol(parts[3]))
        coords.append(xyz)
        i += 1
    return symbols, coords, i


def _detect_coord(head, name):
    if re.search(r"^\$coord\b(?!\s+file=)", head, re.M):
        return 50
    return 0


@reader("turbomole-coord", "Turbomole coord", (".coord", ".tmol"), _detect_coord)
def parse_turbomole_coord(text, name="coord"):
    lines = text.splitlines()
    for k, line in enumerate(lines):
        m = _DATA_GROUP.match(line.strip())
        if m and m.group(1).lower() == "coord":
            opts = m.group(2).lower()
            if "file=" in opts:
                continue
            if "frac" in opts:
                raise ValueError("fractional (periodic) $coord is not supported")
            unit = 1.0 if "ang" in opts else BOHR_TO_ANGSTROM
            symbols, coords, _ = _coord_rows(lines, k + 1, unit)
            mol = Molecule(symbols, coords)
            return finish(name, [Frame(mol, 0, None, None, "input")],
                          [Job(stem(name), lines, program="turbomole")], "TURBOMOLE coord",
                          fmt="turbomole-coord")
    raise ValueError("no inline $coord data group found")


# ---------------------------------------------------------------- gradient file

_CYCLE = re.compile(r"^\s*cycle\s*=\s*(\d+)\s+(?:\S+\s+)*?energy\s*=\s*(-?\d+\.\d+)", re.I)
_CYCLE_ANY = re.compile(_CYCLE.pattern, re.I | re.M)


def _detect_gradient(head, name):
    return 50 if re.search(r"^\$grad\b", head, re.M) and _CYCLE_ANY.search(head) else 0


@reader("turbomole-grad", "Turbomole gradient", (), _detect_gradient)
def parse_turbomole_gradient(text, name="gradient"):
    lines = text.splitlines()
    frames = []
    i, n = 0, len(lines)
    while i < n:
        m = _CYCLE.match(lines[i])
        if not m:
            i += 1
            continue
        cycle, energy = int(m.group(1)), float(m.group(2))
        symbols, coords, i = _coord_rows(lines, i + 1, BOHR_TO_ANGSTROM)
        if symbols:
            frames.append(Frame(Molecule(symbols, coords), 0, cycle, energy, "opt-cycle"))
        # skip the gradient rows (three numbers, no symbol)
        while i < n and not _CYCLE.match(lines[i]) and not lines[i].strip().startswith("$"):
            i += 1
    return finish(name, frames, [Job(stem(name), program="turbomole")], "TURBOMOLE gradient",
                  fmt="turbomole-grad")
