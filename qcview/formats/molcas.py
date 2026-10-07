"""MOLCAS / OpenMolcas output (.log/.out) and simple inputs (&GATEWAY Coord blocks).

Geometries (all read in Angstrom):
  * GATEWAY/SEWARD "Cartesian Coordinates / Bohr, Angstrom" table (Angstrom columns),
  * SEWARD "Cartesian coordinates in Angstrom:" table,
  * SLAPAF "Nuclear coordinates for the next iteration / Angstrom" and
    "Nuclear coordinates of the final structure / Angstrom".
Energies: SCF / KS-DFT totals, RASSCF / CASPT2 root 1, and the SLAPAF "Energy Statistics"
table (used when the module outputs are silent inside a Do-While loop).
A new job starts when GATEWAY runs again after a converged optimisation (e.g. >>> FOREACH
scans), so each constrained optimisation of a scan is its own job.
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, stem, symbol
from .mopac import FrameList

_BANNER = re.compile(r"MOLCASMOLCAS|This copy of MOLCAS|OpenMolcas|^--- Start Module: \w+ at|"
                     r"MOLCAS executing module", re.M)
_VERSION = re.compile(r"\bversion:?\s+(v?\d[\w.\-]*)(?:\s+patch\s*level\s+(\S+))?", re.I)
_MODULE = re.compile(r"^--- Start Module:\s*(\w+)|MOLCAS executing module\s+(\w+)", re.I)
_ENERGIES = [
    re.compile(r"^\s*(?:::)?\s*Total (?:SCF|KS-DFT) energy\s+(-?\d+\.\d+)"),
    re.compile(r"^\s*(?:::)?\s*RASSCF root number\s+1\s+Total energy\s*[:=]\s*(-?\d+\.\d+)"),
    re.compile(r"^\s*root number\s+1\s+E\s*=\s*(-?\d+\.\d+)"),
    re.compile(r"^\s*(?:::)?\s*(?:MS-|XMS-|XDW-|RMS-)?CASPT2 Root\s+1\s+Total energy:\s*(-?\d+\.\d+)"),
    re.compile(r"^\s*(?:::)?\s*Total MBPT2 energy\s+(-?\d+\.\d+)"),
]
_CHARGE = re.compile(r"^\s*(?:Total molecular charge|Molecular charge)\s+(-?\d+\.\d+)")
_SPIN_S = re.compile(r"^\s*(?:Spin quantum number|Total spin, S)\s+(-?\d+\.\d+)\s*$")


def _detect(head, name):
    return 100 if _BANNER.search(head) else 0


def _rows(lines, i, sym_col, xyz_cols, max_skip=6):
    """Table rows after a header: skip up to max_skip header/rule lines, then read rows."""
    n = len(lines)
    i += 1
    skipped = 0
    symbols, coords = [], []
    while i < n:
        parts = lines[i].split()
        ok = len(parts) > max(xyz_cols)
        if ok:
            try:
                xyz = [ffloat(parts[c]) for c in xyz_cols]
            except ValueError:
                ok = False
        if ok and parts[sym_col][0].isalpha():
            symbols.append(symbol(parts[sym_col]))
            coords.append(xyz)
        elif symbols:
            break
        else:
            skipped += 1
            if skipped > max_skip:
                break
        i += 1
    return Molecule(symbols, coords), i


def _slapaf_energy(lines, i):
    """Energy of the last row of the 'Energy Statistics for Geometry Optimization' table."""
    energy = None
    for j in range(i + 1, min(i + 400, len(lines))):
        parts = lines[j].split()
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                energy = ffloat(parts[1])
            except ValueError:
                break
        elif energy is not None:
            break
    return energy


@reader("molcas", "MOLCAS / OpenMolcas output", (".log", ".out"), _detect)
def parse_molcas(text, name="molcas.log"):
    lines = text.splitlines()
    frames = FrameList()
    jobs = []
    version = ""
    seg = {"charge": None, "mult": None, "converged": False, "slapaf": False, "final": False}
    segs = []
    job = 0
    started = False
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not version and i < 200:
            m = _VERSION.search(line)
            if m and ("MOL" in line.upper() or "version" in line):
                version = m.group(1) + (f" patchlevel {m.group(2)}" if m.group(2) else "")
        m = _MODULE.search(line)
        if m:
            module = (m.group(1) or m.group(2)).lower()
            if module == "gateway" and started and seg["final"]:
                segs.append(seg)
                job += 1
                seg = {"charge": None, "mult": None, "converged": False, "slapaf": False, "final": False}
            elif module == "slapaf":
                seg["slapaf"] = True
            i += 1
            continue
        if "Cartesian Coordinates / Bohr, Angstrom" in s:
            mol, i = _rows(lines, i, 1, (5, 6, 7))
            # GATEWAY inside a Do-While loop re-prints the *input* structure (MOLCAS 7.x):
            # once SLAPAF has produced a new geometry, those tables are stale
            if not seg.get("moved"):
                frames.add(mol, job=job, kind="geometry")
            started = True
            continue
        if s.startswith("Cartesian coordinates in Angstrom"):
            mol, i = _rows(lines, i, 1, (2, 3, 4))
            frames.add(mol, job=job, kind="geometry")
            started = True
            continue
        if "Nuclear coordinates for the next iteration / Angstrom" in s or \
                "Nuclear coordinates of the final structure / Angstrom" in s:
            final = "final structure" in s
            mol, i = _rows(lines, i, 0, (1, 2, 3))
            frames.add(mol, job=job, kind="final" if final else "geometry")
            seg["moved"] = True
            if final:
                seg["final"] = True
            started = True
            continue
        if "Energy Statistics for Geometry Optimization" in s:
            e = _slapaf_energy(lines, i)
            if e is not None:
                frames.set_energy(e, job=job, overwrite=False)
        elif s.startswith("Geometry is converged"):
            seg["converged"] = True
        else:
            for rx in _ENERGIES:
                m = rx.match(line)
                if m:
                    frames.set_energy(float(m.group(1)), job=job)
                    break
            else:
                if seg["charge"] is None:
                    m = _CHARGE.match(line)
                    if m:
                        seg["charge"] = int(round(float(m.group(1))))
                if seg["mult"] is None:
                    m = _SPIN_S.match(line)
                    if m:
                        seg["mult"] = int(round(2 * float(m.group(1)))) + 1
        i += 1
    segs.append(seg)

    for k, sg in enumerate(segs):
        title = f"Job {k + 1}" if len(segs) > 1 else stem(name)
        jobs.append(Job(title, [], sg["charge"], sg["mult"], sg["converged"], "molcas"))
        if sg["slapaf"]:
            c = 0
            for f in frames.frames:
                if f.job == k and f.kind == "geometry":
                    c += 1
                    f.kind, f.cycle = "opt-cycle", c
    family = "OpenMolcas" if "OpenMolcas" in text[:50000] else "MOLCAS"
    program = f"{family} {version}" if version else family
    return finish(name, frames.frames, jobs, program, fmt="molcas")


# ---------------------------------------------------------------- input

def _detect_input(head, name):
    if re.search(r"^\s*&(GATEWAY|SEWARD)\b", head, re.I | re.M) and \
            re.search(r"^\s*(Coord|Basis set)\b", head, re.I | re.M):
        return 50
    return 0


@reader("molcas-inp", "MOLCAS input", (".inp", ".input", ".rinp"), _detect_input)
def parse_molcas_input(text, name="molcas.inp"):
    lines = text.splitlines()
    symbols, coords = [], []
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        key = s.split("=")[0].strip().lower()
        if key == "coord" and "=" not in s:
            # inline XYZ: count, comment, atoms (Angstrom; a "bohr"/"a.u." comment means Bohr)
            try:
                count = int(lines[i + 1].split()[0])
            except (IndexError, ValueError):
                i += 1
                continue
            comment = lines[i + 2].lower() if i + 2 < n else ""
            unit = BOHR_TO_ANGSTROM if ("bohr" in comment or "a.u." in comment) else 1.0
            for row in lines[i + 3:i + 3 + count]:
                parts = row.split()
                try:
                    coords.append([ffloat(v) * unit for v in parts[1:4]])
                except (ValueError, IndexError):
                    raise ValueError("bad atom line in MOLCAS Coord block") from None
                symbols.append(symbol(parts[0]))
            break
        if key.startswith("basis set") or key == "basis set":
            # native format: label x y z [Angstrom] ... End of basis
            i += 2
            while i < n and not lines[i].strip().lower().startswith("end of basis"):
                parts = lines[i].split()
                if len(parts) >= 4:
                    try:
                        xyz = [ffloat(v) for v in parts[1:4]]
                    except ValueError:
                        i += 1
                        continue
                    unit = 1.0 if any(p.lower().startswith("angstrom") for p in parts[4:]) else BOHR_TO_ANGSTROM
                    symbols.append(symbol(parts[0]))
                    coords.append([v * unit for v in xyz])
                i += 1
        i += 1
    if not symbols:
        raise ValueError("no inline Coord or Basis set geometry in this MOLCAS input")
    return finish(name, [Frame(Molecule(symbols, coords), 0, None, None, "input")],
                  [Job(stem(name), lines, program="molcas")], "MOLCAS input", fmt="molcas-inp")
