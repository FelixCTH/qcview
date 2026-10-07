"""Spartan (Wavefunction Inc.) output, e.g. MacSPARTAN '08 "voutput" files.

Spartan's quantum module is built on Q-Chem, so the text looks Q-Chem-like but carries
Spartan banners. Each "Spartan ... Quantum Mechanics Module" section is one job (OPT, FREQ,
SP, ...). Geometries: "Standard Nuclear Orientation (Angstroms)" and the optimiser's
"Optimization Cycle: N / Coordinates (Angstroms)" tables. Energies: "Energy is" (optimiser)
and the converged SCF cycle ("Convergence criterion met").
"""

from __future__ import annotations

import re

from . import reader
from ._common import Job, Molecule, ffloat, finish, stem, symbol
from .mopac import FrameList

_BANNER = re.compile(r"SPARTAN\s*'\d\d|Spartan\s*'[O0]?\d\d?\s+Quantum Mechanics", re.I)
_JOB_START = re.compile(r"Spartan\s*'\S+\s+Quantum Mechanics Module", re.I)
_VERSION = re.compile(r"^\s*((?:Mac|PC|Linux)?SPARTAN\s*'\d\d)", re.I)
_OPT_CYCLE = re.compile(r"^\s*Optimization Cycle:\s*(\d+)")
_ENERGY_IS = re.compile(r"^\s*Energy is\s+(-?\d+\.\d+)")
_SCF_DONE = re.compile(r"^\s*\d+\s+(-?\d+\.\d+)\s+\S+\s+Convergence criterion met")
_ELECTRONS = re.compile(r"There are\s+(\d+)\s+alpha and\s+(\d+)\s+beta electrons")
_SUM_CHARGES = re.compile(r"Sum of atomic charges\s*=\s*(-?\d+\.\d+)")
_REM = re.compile(r"^\s*\.\.\.\s+(JOBTYPE|EXCHANGE|CORRELATION|BASIS|METHOD)\s+(\S+)", re.I)


def _detect(head, name):
    return 100 if _BANNER.search(head[:5000]) else 0


def _table(lines, i, sym_col, xyz_cols):
    n = len(lines)
    i += 1
    symbols, coords = [], []
    skipped = 0
    while i < n:
        parts = lines[i].split()
        if len(parts) > max(xyz_cols) and parts[0].isdigit() and parts[sym_col][0].isalpha():
            try:
                coords.append([ffloat(parts[c]) for c in xyz_cols])
            except ValueError:
                break
            symbols.append(symbol(parts[sym_col]))
        elif symbols:
            break
        else:
            skipped += 1
            if skipped > 4:
                break
        i += 1
    return Molecule(symbols, coords), i


@reader("spartan", "Spartan output", (".out", ".log"), _detect)
def parse_spartan(text, name="output"):
    lines = text.splitlines()
    frames = FrameList()
    jobs = []
    version = ""
    job = -1
    info = {}

    def start_job():
        nonlocal job, info
        jobs.append(Job(f"Job {len(jobs) + 1}", [], program="spartan"))
        job = len(jobs) - 1
        info = {"opt": False}

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not version:
            m = _VERSION.match(line)
            if m:
                version = re.sub(r"\s+", " ", m.group(1))
        if _JOB_START.search(line):
            start_job()
            i += 1
            continue
        if job < 0 and ("Standard Nuclear Orientation" in s or _OPT_CYCLE.match(line)):
            start_job()
        if s.startswith("Standard Nuclear Orientation"):
            mol, i = _table(lines, i, 1, (2, 3, 4))
            frames.add(mol, job=job, kind="geometry")
            continue
        m = _OPT_CYCLE.match(line)
        if m:
            info["opt"] = True
            cycle = int(m.group(1))
            j = i + 1
            while j < n and j < i + 4 and not lines[j].strip().startswith("Coordinates"):
                j += 1
            if j < n and lines[j].strip().startswith("Coordinates"):
                mol, i = _table(lines, j, 1, (2, 3, 4))
                frames.add(mol, job=job, kind="opt-cycle", cycle=cycle)
                continue
        elif "OPTIMIZATION CONVERGED" in s and job >= 0:
            jobs[job].converged = True
            last = frames.last
            if last is not None and last.job == job:
                last.kind, last.cycle = "final", None
        else:
            m = _ENERGY_IS.match(line) or _SCF_DONE.match(line)
            if m and job >= 0:
                frames.set_energy(float(m.group(1)), job=job)
            elif job >= 0:
                m = _ELECTRONS.search(line)
                if m and jobs[job].mult is None:
                    jobs[job].mult = int(m.group(1)) - int(m.group(2)) + 1
                m = _SUM_CHARGES.search(line)
                if m and jobs[job].charge is None:
                    jobs[job].charge = int(round(float(m.group(1))))
                m = _REM.match(line)
                if m:
                    key, val = m.group(1).upper(), m.group(2)
                    info[key] = val
                    if key == "JOBTYPE":
                        jobs[job].name = f"{val} (job {job + 1})"
                    parts = [info.get(k) for k in ("JOBTYPE", "EXCHANGE", "BASIS")]
                    jobs[job].route = " ".join(p for p in parts if p and p.lower() != "none") or None
        i += 1
    if not jobs:
        jobs.append(Job(stem(name), program="spartan"))
    return finish(name, frames.frames, jobs, version or "Spartan", fmt="spartan")
