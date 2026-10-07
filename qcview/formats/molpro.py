"""Molpro output (.out) and the detailed log file (.log) written next to it.

Geometries come from
  * "ATOMIC COORDINATES" (SEWARD, Bohr; the CHARGE column gives the nuclear charges used for
    the molecular charge, together with "NUMBER OF ELECTRONS: na+ nb-"),
  * "Optimization point N" tables when the optimisation variables are Cartesian
    (GX1/GY1/GZ1 ... in ANGSTROM or BOHR): "Current" column = cycle N geometry/energy,
    "Next" column of the last point = converged geometry,
  * "Current geometry (xyz format, in Angstrom)" blocks.
Energies: "!<method> ... Energy" result lines (the last one before the next geometry wins,
i.e. the highest level of theory). Geometries of numerical Hessian displacements in the
.log file are skipped.
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Job, Molecule, ffloat, finish, stem, symbol
from .mopac import FrameList

_BANNER = "PROGRAM SYSTEM MOLPRO"
_LOG_PROGRAM = re.compile(r"^1?\s*PROGRAM \* (?:SEWARD|RHF-SCF|RKS-SCF|UHF-SCF|OPT|MP2|CCSD|ALASKA|"
                          r"MULTI|MRCI|RS2C?|HESSIAN)\b.*(?:Authors?:)?", re.M)
_VERSION = re.compile(r"^\s*Version\s+(\S+)", re.M)
_RESULT_E = re.compile(r"^\s*!(\S+(?:\s+STATE\s+\S+)?)\s+(?:total\s+)?energy\s+(-?\d+\.\d+(?:[EeDd][-+]?\d+)?)\s*$",
                       re.I)
_ELECTRONS = re.compile(r"NUMBER OF ELECTRONS:\s*(\d+)\+\s*(\d+)-")
_OPT_POINT = re.compile(r"^\s*Optimization point\s+(\d+)")
_OPT_VAR = re.compile(r"^\s*G([XYZ])(\d+)\s*/\s*(ANGSTROM|BOHR)\s+(\S+)\s+(\S+)\s+(\S+)", re.I)
_OPT_E = re.compile(r"^\s*E\((.*?)\)\s*/\s*Hartree\s+(\S+)\s+(\S+)")


def _detect(head, name):
    if _BANNER in head:
        return 100
    # the .log file has no banner but SEWARD/RHF/OPT "PROGRAM *" headers with Molpro authors
    if len(_LOG_PROGRAM.findall(head)) >= 2 and ("H.-J. Werner" in head or "Werner" in head):
        return 50
    return 0


def _input_echo(lines):
    """Input lines echoed before 'Variables initialized' (only in the .out file)."""
    for k, line in enumerate(lines[:5000]):
        if line.strip().startswith("Variables initialized"):
            j = k - 1
            while j >= 0 and not lines[j]:
                j -= 1
            end = j + 1
            while j >= 0 and lines[j]:
                j -= 1
            return [l[1:] if l.startswith(" ") else l for l in lines[j + 1:end]]
    return []


def _atomic_coordinates(lines, i):
    """Parse an ATOMIC COORDINATES table starting at the header line. Returns
    (Molecule, nuclear charge sum, next index)."""
    n = len(lines)
    i += 1
    while i < n and not lines[i].split():
        i += 1
    if i < n and lines[i].split()[:2] == ["NR", "ATOM"]:
        i += 1
    while i < n and not lines[i].split():
        i += 1
    symbols, coords, zsum = [], [], 0.0
    while i < n:
        parts = lines[i].split()
        if len(parts) < 6 or not parts[0].isdigit():
            break
        try:
            xyz = [ffloat(v) * BOHR_TO_ANGSTROM for v in parts[3:6]]
            zsum += ffloat(parts[2])
        except ValueError:
            break
        symbols.append(symbol(parts[1]))
        coords.append(xyz)
        i += 1
    return Molecule(symbols, coords), zsum, i


def _xyz_block(lines, i):
    """'Current geometry (xyz format, in Angstrom)': blank, count, comment, atoms."""
    n = len(lines)
    i += 1
    while i < n and not lines[i].strip():
        i += 1
    try:
        count = int(lines[i].split()[0])
    except (IndexError, ValueError):
        return None, None, i
    comment = lines[i + 1] if i + 1 < n else ""
    energy = None
    m = re.search(r"ENERGY=\s*(-?\d+\.\d+)", comment)
    if m:
        energy = float(m.group(1))
    symbols, coords = [], []
    for row in lines[i + 2:i + 2 + count]:
        parts = row.split()
        if len(parts) < 4:
            return None, None, i
        symbols.append(symbol(parts[0]))
        coords.append([ffloat(v) for v in parts[1:4]])
    return Molecule(symbols, coords), energy, i + 2 + count


def _opt_table(lines, i, symbols):
    """Parse an 'Optimization point' variable table. Returns (current_mol, next_mol, energy, i)."""
    n = len(lines)
    cur, nxt = {}, {}
    energy = None
    cartesian_only = True
    seen_any = False
    i += 1
    while i < n:
        line = lines[i]
        s = line.strip()
        if s.startswith("Convergence:") or s.startswith("Optimization point") or s.startswith("END OF"):
            break
        m = _OPT_E.match(line)
        if m:
            try:
                energy = ffloat(m.group(3))
            except ValueError:
                pass
        elif s and not s.startswith("Variable"):
            mv = _OPT_VAR.match(line)
            if mv:
                axis, atom, unit = mv.group(1).upper(), int(mv.group(2)), mv.group(3).upper()
                f = BOHR_TO_ANGSTROM if unit == "BOHR" else 1.0
                try:
                    cur[(atom, axis)] = ffloat(mv.group(5)) * f
                    nxt[(atom, axis)] = ffloat(mv.group(6)) * f
                except ValueError:
                    pass
                seen_any = True
            elif re.match(r"^\S+\s*/\s*\S+\s+\S+", s):
                cartesian_only = False
        i += 1
    if not (seen_any and cartesian_only and symbols):
        return None, None, energy, i
    nat = len(symbols)

    def build(values):
        coords = []
        for a in range(1, nat + 1):
            try:
                coords.append([values[(a, ax)] for ax in "XYZ"])
            except KeyError:
                return None
        return Molecule(list(symbols), coords)

    if max(k[0] for k in cur) != nat:
        return None, None, energy, i
    return build(cur), build(nxt), energy, i


def _iter_table_last_energy(lines, i):
    """Last ENERGY(NEW) from the 'ITER. ENERGY(OLD) ENERGY(NEW)' summary."""
    energy = None
    i += 1
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                energy = ffloat(parts[2])
            except ValueError:
                break
            i += 1
            continue
        break
    return energy, i


@reader("molpro", "Molpro output", (".out", ".log"), _detect)
def parse_molpro(text, name="molpro.out"):
    lines = text.splitlines()
    frames = FrameList()
    warnings = []
    version = ""
    m = _VERSION.search(text[:20000]) if _BANNER in text[:20000] else None
    if m:
        version = m.group(1)
    charge = mult = None
    zsum = None
    symbols = []
    displacing = False
    opt_point = None
    last_next = None
    converged = False
    in_opt = False
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if s == "ATOMIC COORDINATES":
            mol, z, i = _atomic_coordinates(lines, i)
            if len(mol):
                symbols = mol.symbols
                zsum = z
                if not displacing:
                    frames.add(mol, kind="geometry")
            continue
        if s.startswith("Current geometry (xyz format"):
            mol, energy, j = _xyz_block(lines, i)
            if mol is not None:
                symbols = mol.symbols
                if not displacing:
                    frames.add(mol, kind="final" if converged and in_opt is False else "geometry",
                               energy=energy)
                i = j
                continue
        m = _OPT_POINT.match(line)
        if m:
            displacing = False
            in_opt = True
            opt_point = int(m.group(1))
            cur, nxt, energy, i = _opt_table(lines, i, symbols)
            if cur is not None:
                frames.add(cur, kind="opt-cycle", cycle=opt_point, energy=energy, lock=energy is not None)
                last_next = nxt
            elif frames.last is not None:
                # internal-coordinate optimisation: the latest printed geometry is this point
                last = frames.last
                if last.kind in ("geometry", "input"):
                    last.kind, last.cycle = "opt-cycle", opt_point
                if energy is not None:
                    last.energy = energy
            continue
        if s.startswith("END OF GEOMETRY OPTIMIZATION"):
            converged = True
            in_opt = False
            final_e = None
            j = i + 1
            while j < n and j < i + 6:
                if lines[j].strip().startswith("ITER."):
                    final_e, _ = _iter_table_last_energy(lines, j)
                    break
                j += 1
            if last_next is not None:
                frames.add(last_next, kind="final", energy=final_e, lock=final_e is not None)
            elif frames.last is not None:
                frames.last.kind, frames.last.cycle = "final", None
                if final_e is not None:
                    frames.last.energy = final_e
            last_next = None
        elif "No convergence" in line and in_opt:
            warnings.append("Geometry optimisation did not converge.")
        elif s.startswith("PROGRAM * OPT"):
            in_opt, displacing, last_next = True, False, None
        elif s.startswith("Starting task") or s.startswith("Incrementing variable "):
            displacing = True  # numerical Hessian/gradient displacements (log file)
        else:
            m = _RESULT_E.match(line)
            if m:
                try:
                    if not displacing:
                        frames.set_energy(ffloat(m.group(2)))
                except ValueError:
                    pass
            elif charge is None:
                m = _ELECTRONS.search(line)
                if m and zsum is not None:
                    na, nb = int(m.group(1)), int(m.group(2))
                    charge = int(round(zsum)) - (na + nb)
                    mult = na - nb + 1
        i += 1

    echo = _input_echo(lines)
    title = None
    for e in echo:
        if e.strip().startswith("***"):
            title = e.strip().lstrip("*,").strip() or None
            break
    route = None
    if echo:
        methods = [e.strip().strip("{}").split(",")[0].split(";")[0] for e in echo]
        known = [mm for mm in methods if mm.lower() in
                 ("hf", "rhf", "uhf", "ks", "rks", "uks", "mp2", "ccsd", "ccsd(t)", "uccsd(t)",
                  "rccsd(t)", "casscf", "multi", "mrci", "rs2", "rs2c", "caspt2", "df-mp2",
                  "df-hf", "df-ks", "optg", "frequencies", "freq", "lmp2", "df-lmp2", "cisd",
                  "qcisd(t)", "bccd(t)", "mp4", "ccsd-f12", "ccsd(t)-f12", "mp2-f12")]
        basis = next((e.strip() for e in echo if e.strip().lower().startswith("basis")), "")
        basis = basis.split("{")[0].strip().rstrip("=").strip()
        basis = "" if basis.lower() == "basis" else basis
        route = " ".join(known + ([basis] if basis else [])) or None
    job = Job(stem(name), echo, charge, mult, converged, "molpro", route, title)
    if any(f.kind == "opt-cycle" for f in frames.frames) and not converged and version:
        warnings.append("Geometry optimisation did not reach convergence in this file.")
    program = f"Molpro {version}" if version else "Molpro"
    return finish(name, frames.frames, [job], program, warnings, fmt="molpro")


# ---------------------------------------------------------------- input

_GEOMETRY_BLOCK = re.compile(r"geometry\s*=\s*\{(.*?)\}", re.I | re.S)
_GEOM_OPTIONS = {"nosym", "noorient", "nosymm", "angstrom", "ang", "bohr", "au", "planeyz",
                 "planexz", "planexy", "symmetry", "orient", "mass", "charge"}


def _detect_input(head, name):
    return 40 if _GEOMETRY_BLOCK.search(head) and re.search(r"^\s*\*\*\*|^\s*basis\s*=|^\s*\{?\s*(r?hf|ks|mp2|ccsd)",
                                                            head, re.I | re.M) else 0


@reader("molpro-inp", "Molpro input", (".inp", ".com"), _detect_input)
def parse_molpro_input(text, name="molpro.inp"):
    """Inline geometry={...} in XYZ format (count, title, atoms; Angstrom) or as Cartesian
    rows 'label,x,y,z' (Bohr unless the block says angstrom). Z-matrices are not supported."""
    from ._common import Frame
    m = _GEOMETRY_BLOCK.search(text)
    if not m:
        raise ValueError("no geometry={...} block in this Molpro input")
    raw = [l.strip() for l in re.split(r"[\n;]", m.group(1))]
    entries = [l for l in raw if l and not l.startswith("!")]
    options = set()
    while entries and entries[0].split(",")[0].strip().lower() in _GEOM_OPTIONS:
        options.update(o.strip().lower() for o in entries.pop(0).split(","))
    symbols, coords = [], []
    if entries and entries[0].isdigit():
        count = int(entries[0])
        # the title line may itself be empty and so dropped from ``entries``
        rows = [r for r in entries[1:] if len(r.replace(",", " ").split()) >= 4][:count]
        unit = 1.0
    else:
        rows = entries
        unit = 1.0 if options & {"angstrom", "ang"} else BOHR_TO_ANGSTROM
    for row in rows:
        parts = [p for p in re.split(r"[,\s]+", row) if p != ""]
        if len(parts) < 4:
            raise ValueError("Molpro Z-matrix geometries are not supported (only Cartesian/XYZ)")
        try:
            coords.append([ffloat(v) * unit for v in parts[-3:]])
        except ValueError:
            raise ValueError("Molpro Z-matrix geometries are not supported (only Cartesian/XYZ)") from None
        symbols.append(symbol(parts[0]))
    lines = text.splitlines()
    title = next((l.strip().lstrip("*,").strip() for l in lines if l.strip().startswith("***")), None)
    # charge / 2S given as variables: "set,charge=1", "set,spin=1" (or "charge=1")
    mc = re.search(r"^\s*(?:set\s*,\s*)?charge\s*=\s*([+-]?\d+)", text, re.I | re.M)
    ms = re.search(r"^\s*(?:set\s*,\s*)?spin\s*=\s*(\d+)", text, re.I | re.M)
    charge = int(mc.group(1)) if mc else None
    mult = int(ms.group(1)) + 1 if ms else None
    job = Job(stem(name), lines, charge, mult, False, "molpro", None, title or None)
    return finish(name, [Frame(Molecule(symbols, coords), 0, None, None, "input")], [job],
                  "Molpro input", fmt="molpro-inp")
