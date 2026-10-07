"""ADF (Amsterdam Density Functional) and AMS driver output.

An ADF output often concatenates several program runs (atomic fragment "Create" runs, the
molecule, property programs such as EPR); each run with a geometry becomes one job.

Geometries (Angstrom unless the header says Bohr):
  * the "G E O M E T R Y" section ATOMS table ("X Y Z ... (Angstrom)"),
  * "Coordinates (Cartesian)" blocks of geometry optimisations (Angstrom columns used),
  * AMS "Atoms / Index Symbol x (angstrom) ..." blocks.
Energies: ADF reports the bonding energy relative to the fragments ("Total Bonding Energy",
"Bond Energy"), not an absolute total energy; AMS "Energy (hartree)". Values in Hartree.
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Job, Molecule, ffloat, finish, symbol
from .mopac import FrameList

_ADF_BANNER = re.compile(r"Amsterdam Density Functional\s+\(ADF\)\s+([\w.]+)")
_AMS_BANNER = re.compile(r"Amsterdam Modeling Suite\s*\(AMS\)|^\s*AMS\s+(20\d\d\.\d+)", re.M)
_RUN_START = re.compile(r"^\s*1?\(INPUT FILE\)|^\s*\*\s+Amsterdam (?:Density Functional|Modeling Suite)")
_BOND_E = re.compile(r"^\s*Total Bonding Energy:\s+(-?\d+\.\d+)")
_BOND_E2 = re.compile(r"Bond Energy\s+\S*\s*(-?\d+\.\d+)\s+a\.u\.")
_CURRENT_E = re.compile(r"^\s*(?:current energy|Energy \(hartree\))\s+(-?\d+\.\d+)", re.I)
_NET_CHARGE = re.compile(r"Net Charge:\s*(-?\d+)")
_SPIN_POLAR = re.compile(r"Spin polar:\s*(-?\d+)")
_TITLE = re.compile(r"^\s*TITLE\s+(.*\S)", re.I)


def _detect(head, name):
    if _ADF_BANNER.search(head) or "Amsterdam Modeling Suite" in head:
        return 100
    return 0


def _atoms_table(lines, i):
    """'ATOMS' table of the G E O M E T R Y section: '1  C   x y z  nucl core mass'."""
    n = len(lines)
    unit = 1.0
    i += 1
    symbols, coords = [], []
    header_limit = i + 6
    while i < n:
        s = lines[i].strip()
        parts = s.split()
        if len(parts) >= 5 and parts[0].isdigit():
            try:
                xyz = [ffloat(v) * unit for v in parts[2:5]]
            except ValueError:
                break
            symbols.append(symbol(parts[1].split(".")[0]))
            coords.append(xyz)
        elif symbols or i > header_limit:
            break
        elif "(bohr)" in s.lower() or "(a.u.)" in s.lower():
            unit = BOHR_TO_ANGSTROM
        i += 1
    return Molecule(symbols, coords), i


def _cartesian_block(lines, i):
    """Optimisation 'Coordinates (Cartesian)' block: idx sym  xb yb zb  xa ya za ..."""
    n = len(lines)
    i += 1
    symbols, coords = [], []
    started = False
    limit = i + 8
    while i < n:
        parts = lines[i].split()
        if len(parts) >= 8 and parts[0].isdigit():
            try:
                xyz = [ffloat(v) for v in parts[5:8]]
            except ValueError:
                break
            symbols.append(symbol(parts[1].split(".")[0]))
            coords.append(xyz)
            started = True
        elif started or i > limit:
            break
        i += 1
    return Molecule(symbols, coords), i


def _ams_atoms(lines, i):
    """AMS 'Index Symbol x (angstrom) y (angstrom) z (angstrom)' block."""
    n = len(lines)
    unit = BOHR_TO_ANGSTROM if "bohr" in lines[i].lower() else 1.0
    i += 1
    symbols, coords = [], []
    while i < n:
        parts = lines[i].split()
        if len(parts) < 5 or not parts[0].isdigit():
            break
        try:
            xyz = [ffloat(v) * unit for v in parts[2:5]]
        except ValueError:
            break
        symbols.append(symbol(parts[1]))
        coords.append(xyz)
        i += 1
    return Molecule(symbols, coords), i


@reader("adf", "ADF / AMS output", (".out", ".log"), _detect)
def parse_adf(text, name="adf.out"):
    lines = text.splitlines()
    frames = FrameList()
    jobs = []
    version = ""
    run = {"title": None, "charge": None, "spin": None, "converged": False, "opt": False,
           "restricted": None}
    run_index = 0
    job_of_run = {}

    def job_index():
        if run_index not in job_of_run:
            job_of_run[run_index] = len(jobs)
            jobs.append(Job(run["title"] or f"Job {len(jobs) + 1}", [], program="adf"))
        return job_of_run[run_index]

    def close_run():
        if run_index in job_of_run:
            job = jobs[job_of_run[run_index]]
            job.charge = run["charge"]
            if run["spin"] is not None:
                job.mult = abs(run["spin"]) + 1
            job.converged = run["converged"]
            if run["title"]:
                job.name = job.title = run["title"]
            if run["opt"]:
                fl = [f for f in frames.frames if f.job == job_of_run[run_index]]
                k = 0
                for f in fl:
                    if f.kind == "geometry":
                        k += 1
                        f.kind, f.cycle = "opt-cycle", k
                if run["converged"] and fl:
                    fl[-1].kind, fl[-1].cycle = "final", None

    in_input = False
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if s.endswith("(INPUT FILE)"):
            close_run()
            run_index += 1
            run = {"title": None, "charge": None, "spin": None, "converged": False, "opt": False,
                   "restricted": None}
            in_input = True
            i += 1
            continue
        if in_input:
            if s.upper() in ("END INPUT", "ENDINPUT") or s.startswith("*****"):
                in_input = False
            else:
                m = _TITLE.match(line)
                if m and not run["title"]:
                    run["title"] = m.group(1).strip()
                if re.match(r"^\s*GEOMETRY\b|^\s*Task\s+GeometryOptimization", line, re.I):
                    run["opt"] = True
            i += 1
            continue
        if not version:
            m = _ADF_BANNER.search(line)
            if m:
                version = f"ADF {m.group(1)}"
            else:
                m = re.search(r"^\s*AMS\s+(20\d\d\.\d+)", line)
                if m:
                    version = f"AMS {m.group(1)}"
        if s.startswith("ATOMS") and i + 1 < n and "X Y Z" in lines[i + 1]:
            mol, i = _atoms_table(lines, i)
            frames.add(mol, job=job_index(), kind="geometry")
            continue
        if s.startswith("Coordinates (Cartesian)"):
            mol, i = _cartesian_block(lines, i)
            frames.add(mol, job=job_index(), kind="geometry")
            continue
        if s.startswith("Index Symbol") and "x (" in s:
            mol, i = _ams_atoms(lines, i)
            frames.add(mol, job=job_index(), kind="geometry")
            continue
        if "R U N   T Y P E" in s:
            if "GEOMETRY OPTIMIZATION" in s.upper() or "TRANSITION STATE" in s.upper():
                run["opt"] = True
        elif "GEOMETRY CONVERGED" in s.upper() or "Geometry optimization converged" in s:
            run["converged"] = True
        elif re.search(r"Optimized geometry|Geometry Convergence after Step", s, re.I):
            run["opt"] = True
        else:
            m = _BOND_E.match(line) or _CURRENT_E.match(line)
            if m:
                frames.set_energy(float(m.group(1)), job=job_of_run.get(run_index, -1))
            else:
                m = _BOND_E2.search(line)
                if m:
                    frames.set_energy(float(m.group(1)), job=job_of_run.get(run_index, -1),
                                      overwrite=False)
                elif run["charge"] is None and _NET_CHARGE.search(line):
                    run["charge"] = int(_NET_CHARGE.search(line).group(1))
                elif run["spin"] is None and _SPIN_POLAR.search(line):
                    run["spin"] = int(_SPIN_POLAR.search(line).group(1))
                elif s.startswith("Molecule:") and run["restricted"] is None:
                    run["restricted"] = "unrestricted" not in s.lower()
        i += 1
    close_run()
    if not version.startswith("AMS"):
        for f in frames.frames:
            if f.energy is not None and not f.note:
                f.note = "bonding energy"  # relative to the fragments, not a total energy
    return finish(name, frames.frames, jobs, version or "ADF", fmt="adf")
