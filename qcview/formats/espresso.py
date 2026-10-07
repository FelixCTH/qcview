"""Quantum ESPRESSO pw.x input (also neb.x image blocks) and pw.x output."""

from __future__ import annotations

import math
import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, same_geometry, stem, symbol
from ..elements import is_element
from .cif import robust, PERIODIC_WARNING, frac_to_cart

RY_TO_HARTREE = 0.5

_CARD_UNIT = re.compile(r"[({]?\s*([A-Za-z_]+)?\s*(?:=\s*([-+0-9.eEdD]+))?\s*[)}]?")


# ---------------------------------------------------------------- Bravais lattices

def ibrav_cell(ibrav, celldm):
    """Lattice vectors in Bohr for a pw.x ibrav and celldm(1..6) (dict index -> value),
    following the PW/Modules/latgen.f90 conventions."""
    a = celldm.get(1, 0.0)
    if a <= 0:
        raise ValueError("celldm(1) or A is required for ibrav != 0")
    ba, ca = celldm.get(2, 0.0), celldm.get(3, 0.0)
    c4, c5, c6 = celldm.get(4, 0.0), celldm.get(5, 0.0), celldm.get(6, 0.0)
    b, c = a * ba, a * ca
    h = a / 2
    if ibrav == 1:
        return [[a, 0, 0], [0, a, 0], [0, 0, a]]
    if ibrav == 2:
        return [[-h, 0, h], [0, h, h], [-h, h, 0]]
    if ibrav == 3:
        return [[h, h, h], [-h, h, h], [-h, -h, h]]
    if ibrav == -3:
        return [[-h, h, h], [h, -h, h], [h, h, -h]]
    if ibrav == 4:
        return [[a, 0, 0], [-h, a * math.sqrt(3) / 2, 0], [0, 0, c]]
    if ibrav in (5, -5):
        tx = math.sqrt((1 - c4) / 2)
        ty = math.sqrt((1 - c4) / 6)
        tz = math.sqrt((1 + 2 * c4) / 3)
        if ibrav == 5:
            return [[a * tx, -a * ty, a * tz], [0, 2 * a * ty, a * tz], [-a * tx, -a * ty, a * tz]]
        ap = a / math.sqrt(3)
        u = tz - 2 * math.sqrt(2) * ty
        v = tz + math.sqrt(2) * ty
        return [[ap * u, ap * v, ap * v], [ap * v, ap * u, ap * v], [ap * v, ap * v, ap * u]]
    if ibrav == 6:
        return [[a, 0, 0], [0, a, 0], [0, 0, c]]
    if ibrav == 7:
        return [[h, -h, c / 2], [h, h, c / 2], [-h, -h, c / 2]]
    if ibrav == 8:
        return [[a, 0, 0], [0, b, 0], [0, 0, c]]
    if ibrav == 9:
        return [[h, b / 2, 0], [-h, b / 2, 0], [0, 0, c]]
    if ibrav == -9:
        return [[h, -b / 2, 0], [h, b / 2, 0], [0, 0, c]]
    if ibrav == 91:
        return [[a, 0, 0], [0, b / 2, -c / 2], [0, b / 2, c / 2]]
    if ibrav == 10:
        return [[h, 0, c / 2], [h, b / 2, 0], [0, b / 2, c / 2]]
    if ibrav == 11:
        return [[h, b / 2, c / 2], [-h, b / 2, c / 2], [-h, -b / 2, c / 2]]
    if ibrav == 12:
        sg = math.sqrt(1 - c4 * c4)
        return [[a, 0, 0], [b * c4, b * sg, 0], [0, 0, c]]
    if ibrav == -12:
        sb = math.sqrt(1 - c5 * c5)
        return [[a, 0, 0], [0, b, 0], [c * c5, 0, c * sb]]
    if ibrav == 13:
        sg = math.sqrt(1 - c4 * c4)
        return [[h, 0, -c / 2], [b * c4, b * sg, 0], [h, 0, c / 2]]
    if ibrav == -13:
        sb = math.sqrt(1 - c5 * c5)
        return [[h, b / 2, 0], [-h, b / 2, 0], [c * c5, 0, c * sb]]
    if ibrav == 14:
        # celldm(4)=cos(bc), (5)=cos(ac), (6)=cos(ab)
        sg = math.sqrt(1 - c6 * c6)
        z = 1 + 2 * c4 * c5 * c6 - c4 * c4 - c5 * c5 - c6 * c6
        if z <= 0 or sg == 0:
            raise ValueError("ibrav=14: impossible cell angles")
        return [[a, 0, 0], [b * c6, b * sg, 0],
                [c * c5, c * (c4 - c5 * c6) / sg, c * math.sqrt(z) / sg]]
    raise ValueError(f"ibrav={ibrav} is not supported")


# ---------------------------------------------------------------- namelists & cards

def _namelists(text):
    """{'system': {'ibrav': '4', 'celldm(1)': '4.6', ...}, ...} (keys lower-case)."""
    out = {}
    for m in re.finditer(r"^\s*&(\w+)(.*?)^\s*/", text, re.S | re.M):
        body = m.group(2)
        entries = {}
        # strip comments outside quotes (pw.x uses '!')
        clean = []
        for line in body.splitlines():
            q, buf = None, []
            for ch in line:
                if q:
                    if ch == q:
                        q = None
                elif ch in "'\"":
                    q = ch
                elif ch == "!":
                    break
                buf.append(ch)
            clean.append("".join(buf))
        body = "\n".join(clean)
        for km in re.finditer(r"([A-Za-z_][\w]*(?:\(\s*\d+(?:\s*,\s*\d+)*\s*\))?)\s*=\s*"
                              r"('[^']*'|\"[^\"]*\"|[^,\s]+)", body):
            key = re.sub(r"\s+", "", km.group(1)).lower()
            entries[key] = km.group(2).strip("'\"")
        out[m.group(1).lower()] = entries
    return out


def _fnum(v):
    return ffloat(v.lower().replace("d", "e")) if v is not None else None


def _celldm(system):
    """celldm dict from celldm(i) or A, B, C, cosAB, cosAC, cosBC (lengths in Angstrom)."""
    ibrav = int(_fnum(system.get("ibrav", "0")))
    cd = {}
    for k in range(1, 7):
        v = system.get(f"celldm({k})")
        if v is not None:
            cd[k] = _fnum(v)
    if not cd.get(1) and system.get("a") is not None:
        A = _fnum(system["a"])
        cd[1] = A / BOHR_TO_ANGSTROM
        if system.get("b") is not None:
            cd[2] = _fnum(system["b"]) / A
        if system.get("c") is not None:
            cd[3] = _fnum(system["c"]) / A
        cos_ab = _fnum(system.get("cosab", "0"))
        cos_ac = _fnum(system.get("cosac", "0"))
        cos_bc = _fnum(system.get("cosbc", "0"))
        cd[4] = cos_bc if ibrav == 14 else cos_ab
        cd[5] = cos_ac
        cd[6] = cos_ab
    return ibrav, cd


def _card_unit(line):
    rest = line.split(None, 1)[1] if len(line.split(None, 1)) > 1 else ""
    m = _CARD_UNIT.match(rest.strip())
    unit = (m.group(1) or "").lower() if m else ""
    value = _fnum(m.group(2)) if m and m.group(2) else None
    return unit, value


def _read_rows(lines, i, n_expected=None):
    """Rows of 'label x y z [...]' from line i; stops at a blank line or a non-atom line."""
    rows = []
    while i < len(lines):
        parts = lines[i].split("!")[0].split("#")[0].split()
        if not parts:
            if rows:
                break
            i += 1
            continue
        if len(parts) < 4 or not parts[0][0].isalpha():
            break
        try:
            xyz = [ffloat(p) for p in parts[1:4]]
        except ValueError:
            break
        rows.append((parts[0], xyz))
        i += 1
        if n_expected and len(rows) == n_expected:
            break
    return rows, i


def _species_map(lines):
    """ATOMIC_SPECIES label -> element (from the label, else from the pseudopotential name)."""
    out = {}
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("ATOMIC_SPECIES"):
            j = i + 1
            while j < len(lines):
                parts = lines[j].split()
                if len(parts) < 3 or not parts[0][0].isalpha() or parts[0].upper() in _CARDS:
                    break
                out[parts[0]] = _element(parts[0], parts[2])
                j += 1
            break
    return out


_CARDS = {"ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "CELL_PARAMETERS", "OCCUPATIONS",
          "CONSTRAINTS", "ATOMIC_FORCES", "ADDITIONAL_K_POINTS", "SOLVENTS", "HUBBARD",
          "BEGIN", "END", "BEGIN_POSITIONS", "END_POSITIONS", "FIRST_IMAGE", "LAST_IMAGE",
          "INTERMEDIATE_IMAGE", "BEGIN_ENGINE_INPUT", "END_ENGINE_INPUT", "BEGIN_PATH_INPUT",
          "END_PATH_INPUT"}


def _element(label, pseudo=None):
    s = symbol(label)
    if is_element(s):
        return s
    if pseudo:
        s = symbol(re.split(r"[._-]", pseudo)[0])
        if is_element(s):
            return s
    return "X"


def _positions_to_angstrom(rows, unit, alat_bohr, cell, species):
    symbols = [species.get(lbl) or _element(lbl) for lbl, _ in rows]
    if unit == "crystal":
        if cell is None:
            raise ValueError("ATOMIC_POSITIONS {crystal} needs a cell")
        coords = [frac_to_cart(xyz, cell) for _, xyz in rows]
    elif unit == "bohr":
        coords = [[x * BOHR_TO_ANGSTROM for x in xyz] for _, xyz in rows]
    elif unit == "angstrom":
        coords = [list(xyz) for _, xyz in rows]
    elif unit in ("alat", ""):
        if not alat_bohr:
            raise ValueError("ATOMIC_POSITIONS in alat units but the lattice parameter is unknown")
        f = alat_bohr * BOHR_TO_ANGSTROM
        coords = [[x * f for x in xyz] for _, xyz in rows]
    else:
        raise ValueError(f"ATOMIC_POSITIONS {{{unit}}} is not supported")
    return symbols, coords


def _cell_card(lines, i, alat_bohr):
    """CELL_PARAMETERS card at line i -> (cell in Angstrom, alat in Bohr)."""
    unit, value = _card_unit(lines[i])
    vecs = []
    j = i + 1
    while len(vecs) < 3 and j < len(lines):
        parts = lines[j].split()
        if parts:
            vecs.append([ffloat(p) for p in parts[:3]])
        j += 1
    if len(vecs) < 3:
        raise ValueError("CELL_PARAMETERS card is incomplete")
    if unit == "angstrom":
        cell = vecs
        alat = alat_bohr or math.sqrt(sum(x * x for x in vecs[0])) / BOHR_TO_ANGSTROM
    elif unit == "bohr" or (unit == "" and not alat_bohr):
        cell = [[x * BOHR_TO_ANGSTROM for x in v] for v in vecs]
        alat = alat_bohr or math.sqrt(sum(x * x for x in vecs[0]))
    else:  # alat, "alat= value", or unitless with celldm(1)
        alat = value or alat_bohr
        if not alat:
            raise ValueError("CELL_PARAMETERS in alat units but the lattice parameter is unknown")
        cell = [[x * alat * BOHR_TO_ANGSTROM for x in v] for v in vecs]
    return cell, alat, j


# ---------------------------------------------------------------- pw.x input

def _detect_input(head, name):
    if not re.search(r"^\s*ATOMIC_POSITIONS", head, re.M | re.I):
        return 0
    if re.search(r"^\s*&system\b", head, re.M | re.I):
        return 60
    if re.search(r"^\s*(FIRST_IMAGE|BEGIN_POSITIONS)", head, re.M | re.I):
        return 50
    return 30


@reader("espresso-in", "Quantum ESPRESSO input", (".in", ".pwi", ".inp", ".crd"), _detect_input)
@robust
def parse_espresso_input(text, name="pw.in"):
    lines = text.splitlines()
    nl = _namelists(text)
    system = nl.get("system", {})
    warnings = []
    cell, alat = None, None
    ibrav = 0
    if system:
        ibrav, cd = _celldm(system)
        alat = cd.get(1) or None
        if ibrav != 0:
            cell = [[x * BOHR_TO_ANGSTROM for x in v] for v in ibrav_cell(ibrav, cd)]
    species = _species_map(lines)
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("CELL_PARAMETERS"):
            if ibrav != 0 and system:
                warnings.append("CELL_PARAMETERS ignored because ibrav != 0.")
            else:
                cell, alat, _ = _cell_card(lines, i, alat)
            break
    nat = int(_fnum(system["nat"])) if "nat" in system else None
    frames = []
    image_note = ""
    for i, line in enumerate(lines):
        up = line.strip().upper()
        if up in ("FIRST_IMAGE", "INTERMEDIATE_IMAGE", "LAST_IMAGE"):
            image_note = up.split("_")[0].capitalize() + " image"
        if not up.startswith("ATOMIC_POSITIONS"):
            continue
        unit, _ = _card_unit(line)
        rows, _ = _read_rows(lines, i + 1, nat)
        if not rows:
            raise ValueError(f"line {i + 1}: ATOMIC_POSITIONS card without atoms")
        if unit == "crystal_sg":
            raise ValueError("ATOMIC_POSITIONS {crystal_sg} (Wyckoff positions) is not supported")
        syms, coords = _positions_to_angstrom(rows, unit, alat, cell, species)
        frames.append(Frame(Molecule(syms, coords, cell=[r[:] for r in cell] if cell else None),
                            0, len(frames) + 1, None, "frame", image_note))
        image_note = ""
    if not frames:
        raise ValueError("no ATOMIC_POSITIONS card found")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "input", None
    if cell:
        warnings.insert(0, PERIODIC_WARNING)
    elif not system or ibrav == 0:
        warnings.append("No cell given in this file (e.g. a neb.x positions fragment); "
                        "showing the atoms without a lattice.")
    if nat and len(frames[0].molecule) != nat:
        warnings.append(f"nat = {nat} but {len(frames[0].molecule)} atoms were read.")
    calc = nl.get("control", {}).get("calculation")
    job = Job(stem(name), program="espresso", route=calc)
    return finish(name, frames, [job], "Quantum ESPRESSO input", warnings, "espresso-in")


# ---------------------------------------------------------------- pw.x output

_ENERGY = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry")
_VERSION = re.compile(r"Program PWSCF\s+(v\.\S+)")
_TAU = re.compile(r"^\s*\d+\s+(\S+)\s+tau\(\s*\d+\)\s*=\s*\(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)")


def _detect_output(head, name):
    return 100 if "Program PWSCF" in head else 0


@reader("espresso-out", "Quantum ESPRESSO pw.x output", (".out", ".log", ".pwo"), _detect_output)
@robust
def parse_espresso_output(text, name="pw.out"):
    lines = text.splitlines()
    n = len(lines)
    warnings = []
    frames = []
    version = ""
    alat = None
    cell = None
    species = {}
    calc = None
    converged = False
    in_final = False
    nat = None

    def add(syms, coords, kind, dedupe):
        mol = Molecule(syms, coords, cell=[r[:] for r in cell] if cell else None)
        if dedupe and frames and same_geometry(frames[-1].molecule, mol, 1e-4) and \
                (frames[-1].molecule.cell == mol.cell or
                 all(abs(p - q) < 1e-4 for u, v in zip(frames[-1].molecule.cell or [], mol.cell or [])
                     for p, q in zip(u, v))):
            if kind == "final":
                frames[-1].kind = "final"
            return
        frames.append(Frame(mol, 0, len(frames) + 1, None, kind))

    i = 0
    while i < n:
        line = lines[i]
        s = line.strip()
        if not version:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)
        if s.startswith("lattice parameter (alat)"):
            alat = ffloat(s.split("=")[1].split()[0])
        elif s.startswith("number of atoms/cell"):
            nat = int(s.split("=")[1])
        elif s.startswith("crystal axes:"):
            try:
                vecs = []
                for k in (1, 2, 3):
                    inside = lines[i + k].split("(")[-1].split(")")[0]
                    vecs.append([ffloat(v) for v in inside.split()])
                cell = [[x * alat * BOHR_TO_ANGSTROM for x in v] for v in vecs]
            except (ValueError, IndexError, TypeError):
                pass
            i += 4
            continue
        elif s.startswith("atomic species") and "pseudopotential" in s:
            j = i + 1
            while j < n and lines[j].split():
                parts = lines[j].split()
                species[parts[0]] = _element(parts[0], parts[-3] if len(parts) >= 5 else None)
                j += 1
        elif s.startswith("site n.") and "positions (alat units)" in s:
            syms, coords = [], []
            j = i + 1
            while j < n:
                m = _TAU.match(lines[j])
                if not m:
                    break
                syms.append(species.get(m.group(1)) or _element(m.group(1)))
                coords.append([ffloat(m.group(k)) * alat * BOHR_TO_ANGSTROM for k in (2, 3, 4)])
                j += 1
            if syms:
                add(syms, coords, "input" if not frames else "opt-cycle", True)
            i = j
            continue
        elif s.startswith("CELL_PARAMETERS"):
            try:
                cell, _, j = _cell_card(lines, i, alat)
            except ValueError:
                j = i + 1
            i = j
            continue
        elif s.startswith("ATOMIC_POSITIONS"):
            unit, _ = _card_unit(s)
            rows, j = _read_rows(lines, i + 1, nat)
            if rows:
                syms, coords = _positions_to_angstrom(rows, unit, alat, cell, species)
                add(syms, coords, "final" if in_final else "opt-cycle", in_final)
            i = j
            continue
        elif s.startswith("Begin final coordinates"):
            in_final = True
        elif s.startswith("End final coordinates"):
            in_final = False
        elif "bfgs converged" in s or "End of BFGS Geometry Optimization" in s:
            converged = True
        elif s.startswith("calculation") or "Molecular Dynamics Calculation" in s:
            if "Molecular Dynamics" in s:
                calc = "md"
        else:
            m = _ENERGY.match(line)
            if m and frames:
                if frames[-1].energy is None:
                    frames[-1].energy = float(m.group(1)) * RY_TO_HARTREE
                elif frames[-1].kind == "final":
                    frames[-1].note = "energy of the final scf: %.8f Ry" % float(m.group(1))
        i += 1
    if not frames:
        raise ValueError("no atomic positions found in this PWSCF output")
    if calc == "md":
        for k, f in enumerate(frames):
            if f.kind != "input":
                f.kind = "md"
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    else:
        for k, f in enumerate(frames):
            f.cycle = k + 1
    if any(f.molecule.cell for f in frames):
        warnings.insert(0, PERIODIC_WARNING)
    job = Job(stem(name), program="espresso", converged=converged)
    return finish(name, frames, [job], f"Quantum ESPRESSO PWSCF {version}".strip(), warnings,
                  "espresso-out")
