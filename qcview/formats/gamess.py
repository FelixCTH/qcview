"""GAMESS-US and Firefly / PC GAMESS: outputs, $DATA inputs (.inp, punch .dat),
MD/DRC trajectories (.irc "ircdata") and NAMD-style .trj trajectories.

Firefly (formerly PC GAMESS) is a GAMESS-US derivative with the same output layout; the
reader sets Job.program to "firefly" or "gamess" depending on the banner.

The point-group helpers (``point_group_ops``, ``expand_symmetry``) are also used by the
NWChem input reader.
"""

from __future__ import annotations

import math
import re

from . import reader
from ._common import (
    BOHR_TO_ANGSTROM, KCAL_TO_HARTREE, Frame, Job, Molecule, ffloat, finish, same_geometry,
    stem, symbol,
)
from ..elements import SYMBOLS

# ---------------------------------------------------------------- element names

_ELEMENT_NAMES = {
    "HYDROGEN": "H", "HELIUM": "He", "LITHIUM": "Li", "BERYLLIUM": "Be", "BORON": "B",
    "CARBON": "C", "NITROGEN": "N", "OXYGEN": "O", "FLUORINE": "F", "NEON": "Ne",
    "SODIUM": "Na", "MAGNESIUM": "Mg", "ALUMINUM": "Al", "ALUMINIUM": "Al", "SILICON": "Si",
    "PHOSPHORUS": "P", "PHOSPHOROUS": "P", "SULFUR": "S", "SULPHUR": "S", "CHLORINE": "Cl",
    "ARGON": "Ar", "POTASSIUM": "K", "CALCIUM": "Ca", "SCANDIUM": "Sc", "TITANIUM": "Ti",
    "VANADIUM": "V", "CHROMIUM": "Cr", "MANGANESE": "Mn", "IRON": "Fe", "COBALT": "Co",
    "NICKEL": "Ni", "COPPER": "Cu", "ZINC": "Zn", "GALLIUM": "Ga", "GERMANIUM": "Ge",
    "ARSENIC": "As", "SELENIUM": "Se", "BROMINE": "Br", "KRYPTON": "Kr", "RUBIDIUM": "Rb",
    "STRONTIUM": "Sr", "YTTRIUM": "Y", "ZIRCONIUM": "Zr", "NIOBIUM": "Nb",
    "MOLYBDENUM": "Mo", "TECHNETIUM": "Tc", "RUTHENIUM": "Ru", "RHODIUM": "Rh",
    "PALLADIUM": "Pd", "SILVER": "Ag", "CADMIUM": "Cd", "INDIUM": "In", "TIN": "Sn",
    "ANTIMONY": "Sb", "TELLURIUM": "Te", "IODINE": "I", "XENON": "Xe", "CESIUM": "Cs",
    "CAESIUM": "Cs", "BARIUM": "Ba", "LANTHANUM": "La", "HAFNIUM": "Hf", "TANTALUM": "Ta",
    "TUNGSTEN": "W", "RHENIUM": "Re", "OSMIUM": "Os", "IRIDIUM": "Ir", "PLATINUM": "Pt",
    "GOLD": "Au", "MERCURY": "Hg", "THALLIUM": "Tl", "LEAD": "Pb", "BISMUTH": "Bi",
    "URANIUM": "U",
}


def element(name, charge=None):
    """Element of a GAMESS atom: the nuclear charge decides (names are free labels such as
    'CARBON' or 'C1'); for ghost/dummy atoms (charge <= 0) the name is used."""
    if charge is not None:
        z = int(round(abs(charge)))
        if 0 < z < len(SYMBOLS) and abs(abs(charge) - z) < 1e-6:
            return SYMBOLS[z]
    up = name.upper()
    for full, sym in _ELEMENT_NAMES.items():
        if up.startswith(full):
            return sym
    return symbol(name)


# ---------------------------------------------------------------- point-group symmetry

def _mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


_E = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_SIGMA_H = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))   # mirror plane XY
_SIGMA_XZ = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))  # mirror plane XZ
_C2X = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
_INV = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
_C3_111 = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))    # (x,y,z) -> (z,x,y)
_SIGMA_D = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))   # mirror plane x = y


def parse_point_group(text, naxis=None):
    """('CNV', 2)-style (family, order) from 'Cnv 2', 'C2v', 'DNH 3', 'Td', 'S4', 'Cs'..."""
    t = text.strip().upper().replace(" ", "")
    m = re.match(r"^([CDS])(\d+)([VHD]?)$", t)
    if m:
        fam, n, suffix = m.group(1), int(m.group(2)), m.group(3)
        if fam == "S":
            if n % 2:
                raise ValueError(f"point group {text.strip()} is not supported")
            return "S2N", n // 2
        if fam == "C" and n == 1 and not suffix:
            return "C1", 1
        return {"C": "CN", "D": "DN"}[fam] + suffix, n
    if t in ("C1", "CS", "CI", "T", "TD", "TH", "O", "OH", "I", "IH"):
        return t, 1
    if t in ("CN", "CNV", "CNH", "DN", "DNH", "DND", "S2N"):
        return t, int(naxis or 1)
    raise ValueError(f"unknown point group '{text.strip()}'")


def point_group_ops(family, n=1):
    """All symmetry operations (3x3 matrices) of a point group in the GAMESS/NWChem master
    frame: principal axis z, a C2 axis along x (D groups), sigma_v containing XZ, sigma_h = XY;
    cubic groups with C2 axes along x, y, z and a C3 axis along (1,1,1)."""
    rot = _rot_z(2 * math.pi / n) if n > 1 else _E
    gens = {
        "C1": [], "CS": [_SIGMA_H], "CI": [_INV], "CN": [rot], "CNV": [rot, _SIGMA_XZ],
        "CNH": [rot, _SIGMA_H], "DN": [rot, _C2X], "DNH": [rot, _C2X, _SIGMA_H],
        "DND": [rot, _C2X, _mul(_rot_z(math.pi / n), _SIGMA_H)],
        "S2N": [_mul(_rot_z(math.pi / n), _SIGMA_H)],
        "T": [_rot_z(math.pi), _C3_111], "TH": [_rot_z(math.pi), _C3_111, _INV],
        "TD": [_rot_z(math.pi), _C3_111, _SIGMA_D],
        "O": [_rot_z(math.pi / 2), _C3_111], "OH": [_rot_z(math.pi / 2), _C3_111, _INV],
    }.get(family)
    if gens is None:
        raise ValueError(f"point group {family} is not supported; use C1 or an output file")

    def key(m):
        return tuple(round(v, 6) + 0.0 for row in m for v in row)

    ops = {key(_E): _E}
    frontier = [_E]
    while frontier:
        new = []
        for a in frontier:
            for g in gens:
                p = _mul(g, a)
                k = key(p)
                if k not in ops:
                    ops[k] = p
                    new.append(p)
        frontier = new
        if len(ops) > 200:
            raise ValueError("symmetry group generation failed")
    return list(ops.values())


def expand_symmetry(symbols, coords, family, n=1, tol=0.01):
    """Generate symmetry-equivalent atoms from the unique ones (duplicates within tol Å are
    dropped, so a full Cartesian list passes through unchanged)."""
    if family == "C1":
        return list(symbols), [list(c) for c in coords]
    ops = point_group_ops(family, n)
    out_s, out_c = [], []
    tol2 = tol * tol
    for s, c in zip(symbols, coords):
        for op in ops:
            p = [op[i][0] * c[0] + op[i][1] * c[1] + op[i][2] * c[2] for i in range(3)]
            if any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 < tol2
                   for q in out_c):
                continue
            out_s.append(s)
            out_c.append(p)
    return out_s, out_c


# ---------------------------------------------------------------- shared regexes

_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?")
_VERSION_US = re.compile(r"GAMESS VERSION\s*=\s*(.+?)\s*\*")
_VERSION_FF = re.compile(r"Firefly version\s+([\w.]+)")
_VERSION_PC = re.compile(r"PC GAMESS version\s+([\w.]+(?:\s*\([^)]*\))?)")
_BEGUN = re.compile(r"EXECUTION OF (?:PC GAMESS|GAMESS|FIREFLY) BEGUN", re.I)
_CARD = re.compile(r"^\s*INPUT CARD>(.*)$")
_CHARGE = re.compile(r"CHARGE OF MOLECULE\s*=\s*(-?\d+)")
_MULT = re.compile(r"(?:SPIN|STATE) MULTIPLICITY\s*=\s*(\d+)")
_MULT_ICHARG = re.compile(r"^\s*MULT\s*=\s*(\d+)\s+ICHARG=\s*(-?\d+)")
_RUNTYP = re.compile(r"RUNTYP=\s*(\w+)")
_SCFTYP_LINE = re.compile(r"^\s*SCFTYP=\S+\s+RUNTYP=\S+")
_FINAL_E = re.compile(r"FINAL\s+(?:\S+\s+)?ENERGY IS\s+(-?\d+\.\d+)")
_NSERCH_BEGIN = re.compile(r"BEGINNING GEOMETRY SEARCH POINT NSERCH=\s*(\d+)|^1?\s*NSERCH=\s*(\d+)\s*$")
_NSERCH_E = re.compile(r"^\s*NSERCH[=:]\s*(\d+)\s+(?:ENERGY=|E=)\s*(-?\d+\.\d+)")
_MP2_E = re.compile(r"^\s*E\(MP2\)\s*=\s*(-?\d+\.\d+)")
_IRC_POINT = re.compile(r"POINT\s+(\d+)\s+ON THE REACTION PATH")
_IRC_ENERGY = re.compile(r"^\s*TOTAL ENERGY\s*=\s*(-?\d+\.\d+)\s+HARTREE")
_HAS_ENERGY = re.compile(r"HAS ENERGY VALUE\s+(-?\d+\.\d+)")


def _detect_output(head, name):
    if re.search(r"GAMESS VERSION\s*=|Firefly version\s+\d|PC GAMESS version\s+\d", head):
        return 100
    if _BEGUN.search(head):
        return 100
    return 0


def _atom_row(line, unit):
    """(symbol, [x, y, z]) from 'NAME CHARGE X Y Z' or None."""
    parts = line.split(None, 1)
    if len(parts) < 2 or not parts[0][0].isalpha():
        return None
    nums = _NUM.findall(parts[1])
    if len(nums) < 4:
        return None
    if len(nums) > 4 and not re.fullmatch(r"[\s\d.eEdD+-]*", parts[1]):
        return None
    try:
        values = [ffloat(v) for v in nums[:4]]
    except ValueError:
        return None
    return element(parts[0], values[0]), [v * unit for v in values[1:4]], values[0]


def _read_rows(lines, i, unit):
    """Consecutive atom rows starting at i -> (symbols, coords, ghosts, next index)."""
    symbols, coords, ghosts = [], [], 0
    n = len(lines)
    while i < n:
        row = _atom_row(lines[i], unit)
        if row is None:
            break
        symbols.append(row[0])
        coords.append(row[1])
        ghosts += row[2] <= 0
        i += 1
    return symbols, coords, ghosts, i


def _refine(coarse, precise):
    """Prefer the more precise copy of the same number (e.g. NSERCH line vs SCF energy)."""
    if precise is not None and abs(coarse - precise) < 6e-7:
        return precise
    return coarse


# ---------------------------------------------------------------- input groups

def input_groups(lines):
    """Parse GAMESS namelist groups from input lines -> list of (NAME, text).
    Groups start with ' $NAME' (a space in column 1); other lines in column 1 are comments."""
    groups = []
    current, buf = None, []
    for raw in lines:
        if current is None:
            m = re.match(r"^\s?\$(\w+)(.*)$", raw)
            if not m or raw.lstrip().startswith("!"):
                continue
            current, rest = m.group(1).upper(), m.group(2)
            if current == "END":
                current = None
                continue
            buf = []
            if current == "DATA":
                groups.append((current, None))  # handled separately (line structure)
                current = None
                continue
            end = re.search(r"\$END\b", rest, re.I)
            if end:
                groups.append((current, rest[:end.start()].strip()))
                current = None
            else:
                buf.append(rest)
        else:
            line = raw.split("!", 1)[0]
            end = re.search(r"\$END\b", line, re.I)
            if end:
                buf.append(line[:end.start()])
                groups.append((current, " ".join(b.strip() for b in buf if b.strip())))
                current = None
            else:
                buf.append(line)
    return groups


def _keyword(groups, group, key):
    """Value of KEY= in the named group(s) (last wins), upper-cased, or None."""
    value = None
    for g, text in groups:
        if g == group and text:
            m = None
            for m in re.finditer(rf"(?<![\w(]){key}\s*=\s*([^\s,]+)", text, re.I):
                pass
            if m:
                value = m.group(1).upper()
    return value


def _contrl_route(groups):
    parts = [text for g, text in groups if g == "CONTRL" and text]
    return " ".join(" ".join(p.split()) for p in parts) or None


def _is_float(tok):
    try:
        ffloat(tok)
        return True
    except ValueError:
        return False


def parse_data_group(lines, groups=None):
    """Read the $DATA group from GAMESS input lines.

    Returns (title, symbols, coords[Angstrom]) with symmetry-equivalent atoms generated.
    Raises ValueError for unsupported layouts (internal coordinates, non-standard frames)."""
    groups = groups if groups is not None else input_groups(lines)
    start = None
    for k, raw in enumerate(lines):
        if re.match(r"^\s?\$DATA\b", raw, re.I):
            start = k
            break
    if start is None:
        raise ValueError("no $DATA group found")
    body = []
    for raw in lines[start + 1:]:
        if re.match(r"^\s*\$END\b", raw, re.I):
            break
        body.append(raw.rstrip())
    if len(body) < 2:
        raise ValueError("$DATA group is too short")
    title = body[0].strip()
    group_tokens = body[1].split()
    if not group_tokens:
        raise ValueError("$DATA group has no point-group line")
    family, naxis = parse_point_group(group_tokens[0],
                                      group_tokens[1] if len(group_tokens) > 1 else None)
    rest = body[2:]
    if family != "C1" and rest:
        if not rest[0].strip():
            rest = rest[1:]
        else:
            toks = rest[0].split()
            if toks and all(_is_float(t) for t in toks[:6]) and len(toks) >= 6:
                raise ValueError("non-standard symmetry frame in $DATA is not supported")

    units = _keyword(groups, "CONTRL", "UNITS") or "ANGS"
    unit = BOHR_TO_ANGSTROM if units.startswith("BOHR") else 1.0
    coord = _keyword(groups, "CONTRL", "COORD") or "UNIQUE"
    if coord in ("ZMT", "ZMTMPC"):
        from .qchem import zmatrix_to_cartesian
        rows = [r for r in rest if r.strip()]
        symbols, coords = zmatrix_to_cartesian(rows)
        return title, symbols, [[v * unit for v in c] for c in coords]
    if coord not in ("UNIQUE", "CART", "PRINAXIS", "HINT") or coord == "HINT":
        raise ValueError(f"COORD={coord} input is not supported; open the output file instead")

    inline_basis = _keyword(groups, "BASIS", "GBASIS") is None and \
        _keyword(groups, "CONTRL", "BASNAM") is None

    symbols, coords = [], []
    k, n = 0, len(rest)
    while k < n:
        line = rest[k]
        toks = line.split()
        k += 1
        if not toks:
            continue
        if not toks[0][0].isalpha() or len(toks) < 2 or not _is_float(toks[1]):
            raise ValueError(f"cannot read $DATA atom line: {line.strip()!r}")
        values = toks[2:5]
        if not all(_is_float(t) for t in values):
            raise ValueError(f"cannot read $DATA atom line: {line.strip()!r}")
        # omitted trailing coordinates are zero (free-format input)
        xyz = [ffloat(t) * unit for t in values] + [0.0] * (3 - len(values))
        symbols.append(element(toks[0], ffloat(toks[1])))
        coords.append(xyz)
        if inline_basis and k < n and rest[k].strip():
            nxt = rest[k].split()
            looks_like_atom = (len(nxt) >= 5 and nxt[0][0].isalpha() and
                               all(_is_float(t) for t in nxt[1:5]))
            if not looks_like_atom:  # basis set shells follow, terminated by a blank line
                while k < n and rest[k].strip():
                    k += 1
    if not symbols:
        raise ValueError("no atoms in the $DATA group")
    symbols, coords = expand_symmetry(symbols, coords, family, naxis)
    return title, symbols, coords


# ---------------------------------------------------------------- output

@reader("gamess-out", "GAMESS-US / Firefly output", (".out", ".log", ".gam"), _detect_output)
def parse_gamess_output(text, name="gamess.out"):
    lines = text.splitlines()
    n = len(lines)
    jobs, frames, warnings = [], [], []
    version_us = version_ff = None
    ghosts_seen = False
    state = {}

    def new_job():
        jobs.append(Job(f"{stem(name)} #{len(jobs) + 1}" if jobs else stem(name),
                        program="gamess"))
        state.update(job=len(jobs) - 1, runtyp="", cycle=None, located=False, predicted=False,
                     irc_point=None, irc_energy=None, last_scf=None, scan_start=len(frames),
                     scan_count=0)

    def job():
        if not jobs:
            new_job()
        return state["job"]

    def last_frame():
        if frames and frames[-1].job == state.get("job"):
            return frames[-1]
        return None

    def add(symbols, coords, kind, cycle=None, energy=None, note=""):
        mol = Molecule(symbols, coords)
        j = job()
        last = last_frame()
        if last is not None:
            if same_geometry(last.molecule, mol, 1e-4):
                if kind != "geometry":
                    last.kind, last.cycle = kind, cycle if cycle is not None else last.cycle
                if energy is not None:
                    last.energy = energy
                if note:
                    last.note = note
                return last
            # initial (QM-only) geometry followed by the same atoms plus EFP fragments
            k = len(last.molecule)
            if (last.kind == "geometry" and last.energy is None and len(mol) > k and
                    same_geometry(last.molecule, Molecule(symbols[:k], coords[:k]), 1e-4)):
                frames.pop()
        frames.append(Frame(mol, j, cycle, energy, kind, note))
        return frames[-1]

    i = 0
    while i < n:
        line = lines[i]

        if version_us is None and "GAMESS VERSION" in line:
            m = _VERSION_US.search(line)
            if m:
                version_us = " ".join(m.group(1).split())
        if version_ff is None and ("Firefly version" in line or "PC GAMESS version" in line):
            m = _VERSION_FF.search(line)
            if m:
                version_ff = f"Firefly {m.group(1)}"
            else:
                m = _VERSION_PC.search(line)
                if m:
                    version_ff = f"PC GAMESS {' '.join(m.group(1).split())}"

        if _BEGUN.search(line):
            new_job()
            i += 1
            continue

        m = _CARD.match(line)
        if m:
            jobs[job()].input_lines.append(m.group(1).rstrip())
            i += 1
            continue

        if "COORDINATES (BOHR)" in line and "ATOM" in line and "ATOMIC" in line:
            symbols, coords, ghosts, i = _read_rows(lines, i + 2, BOHR_TO_ANGSTROM)
            if symbols:
                ghosts_seen = ghosts_seen or ghosts > 0
                kind = "irc" if state.get("runtyp") == "IRC" else "geometry"
                add(symbols, coords, kind, 0 if kind == "irc" else None)
            continue

        if "COORDINATES OF ALL ATOMS ARE" in line:
            unit = BOHR_TO_ANGSTROM if "BOHR" in line else 1.0
            k = i + 1
            while k < n and k < i + 4 and _atom_row(lines[k], unit) is None:
                k += 1  # header + dashes
            symbols, coords, ghosts, i = _read_rows(lines, k, unit)
            if i < n and "FRAGMENT MULTIPOLE CENTERS" in lines[i]:
                extra_s, extra_c, i = _efp_atoms(lines, i + 1)
                symbols, coords = symbols + extra_s, coords + extra_c
            if not symbols:
                continue
            job()
            if state["irc_point"] is not None:
                add(symbols, coords, "irc", state["irc_point"],
                    _refine(state["irc_energy"], state["last_scf"])
                    if state["irc_energy"] is not None else None)
                state["irc_point"] = state["irc_energy"] = None
            elif state["located"]:
                last = last_frame()
                f = add(symbols, coords, "final", last.cycle if last else None)
                if f.energy is None and last is not None and last is not f:
                    f.energy = last.energy
                state["located"] = False
            elif state["predicted"]:
                last = last_frame()
                state["predicted"] = False
                if last is not None and same_geometry(last.molecule,
                                                      Molecule(symbols, coords), 1e-4):
                    continue  # no step was taken (e.g. the SCF failed)
                cyc = (last.cycle or 0) + 1 if last else None
                add(symbols, coords, "opt-cycle", cyc,
                    note="predicted next geometry (not computed)")
                state["predicted"] = False
            elif state["cycle"] is not None:
                add(symbols, coords, "opt-cycle", state["cycle"])
                state["cycle"] = None
            elif state["runtyp"] in ("OPTIMIZE", "SADPOINT", "RSURFACE", "SURFACE"):
                last = last_frame()
                add(symbols, coords, "opt-cycle", (last.cycle or 0) + 1 if last else 1)
            else:
                add(symbols, coords, "geometry")
            continue

        if "---- SURFACE MAPPING GEOMETRY ----" in line:
            i = _surface_point(lines, i, frames, state, job())
            continue

        m = _NSERCH_BEGIN.search(line)
        if m:
            state["cycle"] = int(m.group(1) or m.group(2)) + 1
            job()
            i += 1
            continue

        m = _NSERCH_E.match(line)
        if m:
            value = float(m.group(2))
            last = last_frame()
            if last is not None and last.kind in ("opt-cycle", "geometry"):
                last.energy = _refine(value, last.energy if last.energy is not None
                                      else state["last_scf"])
            i += 1
            continue

        m = _FINAL_E.search(line)
        if m and jobs:
            value = float(m.group(1))
            if value != 0.0:
                state["last_scf"] = value
                last = last_frame()
                if last is not None and last.energy is None:
                    last.energy = value
            i += 1
            continue

        m = _MP2_E.match(line)
        if m and jobs:
            last = last_frame()
            if last is not None:
                last.energy = float(m.group(1))
            i += 1
            continue

        if jobs:
            jb = jobs[state["job"]]
            if "EQUILIBRIUM GEOMETRY LOCATED" in line or "SADDLE POINT LOCATED" in line:
                state["located"] = True
                if state["runtyp"] not in ("RSURFACE", "SURFACE"):
                    jb.converged = True
            elif "THE NEXT PREDICTED SET OF COORDINATES FOLLOWS" in line:
                state["predicted"] = True
            elif "ON THE REACTION PATH" in line:
                m = _IRC_POINT.search(line)
                if m:
                    state["irc_point"] = int(m.group(1))
            elif state["irc_point"] is not None and _IRC_ENERGY.match(line):
                state["irc_energy"] = float(_IRC_ENERGY.match(line).group(1))
            elif jb.charge is None and _CHARGE.search(line):
                jb.charge = int(_CHARGE.search(line).group(1))
            elif jb.mult is None and _MULT.search(line):
                jb.mult = int(_MULT.search(line).group(1))
            elif _MULT_ICHARG.match(line):
                m = _MULT_ICHARG.match(line)
                if jb.mult is None:
                    jb.mult = int(m.group(1))
                if jb.charge is None:
                    jb.charge = int(m.group(2))
            elif not state["runtyp"] and _SCFTYP_LINE.match(line):
                state["runtyp"] = _RUNTYP.search(line).group(1).upper()
                jb.route = jb.route or " ".join(line.split())
                _apply_runtyp(frames, state)
            elif line.strip() == "RUN TITLE" and jb.title is None and i + 2 < n:
                jb.title = lines[i + 2].strip() or None
        i += 1

    if not jobs:
        raise ValueError("no GAMESS job found")
    family = "firefly" if version_ff is not None else "gamess"
    for jb in jobs:
        jb.program = family
        groups = input_groups(jb.input_lines)
        jb.route = _contrl_route(groups) or jb.route
        if jb.charge is None and _keyword(groups, "CONTRL", "ICHARG"):
            try:
                jb.charge = int(_keyword(groups, "CONTRL", "ICHARG"))
            except ValueError:
                pass
        if jb.mult is None and _keyword(groups, "CONTRL", "MULT"):
            try:
                jb.mult = int(_keyword(groups, "CONTRL", "MULT"))
            except ValueError:
                pass
    if ghosts_seen:
        warnings.append("Ghost atoms (zero or negative nuclear charge) are shown as normal atoms.")
    program = version_ff or (f"GAMESS (US) {version_us}" if version_us else "GAMESS")
    return finish(name, frames, jobs, program, warnings, "gamess-out")


def _apply_runtyp(frames, state):
    """Once RUNTYP is known: the initial geometry of an IRC run is point 0."""
    if state["runtyp"] == "IRC":
        for f in frames:
            if f.job == state["job"] and f.kind == "geometry":
                f.kind, f.cycle = "irc", 0


def _efp_atoms(lines, i):
    """Atoms of EFP fragments from 'COORDINATES OF FRAGMENT MULTIPOLE CENTERS (ANGS)'.
    Only atomic centres (names 'Z<element><n>') are kept; bond midpoints are skipped."""
    symbols, coords = [], []
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if not s or s.startswith("MULTIPOLE NAME") or set(s) == {"-"} or s.startswith("FRAGNAME"):
            if not s and symbols:
                break
            i += 1
            continue
        parts = s.split()
        if len(parts) != 4:
            break
        try:
            xyz = [ffloat(v) for v in parts[1:4]]
        except ValueError:
            break
        m = re.match(r"^Z([A-Za-z]{1,2}?)\d*$", parts[0])
        if m:
            symbols.append(symbol(m.group(1)))
            coords.append(xyz)
        i += 1
    return symbols, coords, i


def _surface_point(lines, i, frames, state, job):
    """'---- SURFACE MAPPING GEOMETRY ----' block of a (relaxed) PES scan: replace the
    optimisation steps of this scan point by one 'scan' frame."""
    n = len(lines)
    k = i + 1
    energy, coord_note = None, ""
    symbols, coords = [], []
    while k < n and not lines[k].strip().startswith("-----"):
        s = lines[k].strip()
        m = _HAS_ENERGY.search(s)
        if m:
            energy = float(m.group(1))
        elif s.startswith("COORD"):
            coord_note = " ".join(s.split())
        else:
            parts = s.split()
            if len(parts) == 4 and parts[0][0].isalpha():
                try:
                    coords.append([ffloat(v) for v in parts[1:4]])
                    symbols.append(symbol(parts[0]))
                except ValueError:
                    pass
        k += 1
    start = state["scan_start"]
    region = [f for f in frames[start:] if f.job == job]
    best = None
    if symbols:
        block = Molecule(symbols, coords)
        for f in reversed(region):
            if len(f.molecule) == len(block) and same_geometry(f.molecule, block, 2e-5):
                best = f.molecule
                break
        if best is None:
            best = block
    elif region:
        best = region[-1].molecule
    del frames[start:]
    if best is not None:
        state["scan_count"] += 1
        frames.append(Frame(best, job, state["scan_count"], energy, "scan", coord_note))
    state["scan_start"] = len(frames)
    state["located"] = False
    return k + 1


# ---------------------------------------------------------------- input / punch $DATA

_DATA_LINE = re.compile(r"^\s?\$DATA\s*$", re.I | re.M)


def _detect_input(head, name):
    if not _DATA_LINE.search(head):
        return 0
    return 50 if re.search(r"^\s?\$(CONTRL|BASIS|SYSTEM|SCF)\b", head, re.I | re.M) else 40


@reader("gamess-inp", "GAMESS-US / Firefly input ($DATA)", (".inp",), _detect_input)
def parse_gamess_input(text, name="gamess.inp"):
    lines = text.splitlines()
    groups = input_groups(lines)
    title, symbols, coords = parse_data_group(lines, groups)
    job = Job(stem(name), lines, program="gamess", route=_contrl_route(groups),
              title=title or None)
    for key, attr in (("ICHARG", "charge"), ("MULT", "mult")):
        value = _keyword(groups, "CONTRL", key)
        if value is not None:
            try:
                setattr(job, attr, int(value))
            except ValueError:
                pass
    frame = Frame(Molecule(symbols, coords), 0, kind="input")
    return finish(name, [frame], [job], "GAMESS input", fmt="gamess-inp")


# ---------------------------------------------------------------- MD / DRC trajectories

_IRC_HEADER = re.compile(r"^\s*TIME\s+KINETIC\s+POTENTIAL\s+TOTAL", re.M)
_IRC_COORDS = re.compile(r"CARTESIAN COORDINATES \(BOHR\)\s+VELOCITY", re.M)


def _detect_ircdata(head, name):
    return 50 if _IRC_HEADER.search(head) and _IRC_COORDS.search(head) else 0


@reader("gamess-irc", "GAMESS MD/DRC trajectory (.irc, ircdata)", (".irc",), _detect_ircdata)
def parse_gamess_ircdata(text, name="ircdata"):
    """Blocks of 'TIME KINETIC POTENTIAL TOTAL' energies followed by Cartesian coordinates
    (Bohr) and velocities, one per MD/DRC step."""
    lines = text.splitlines()
    frames = []
    i, n = 0, len(lines)
    time = energy = None
    while i < n:
        line = lines[i]
        if _IRC_HEADER.match(line):
            k = i + 1
            while k < n and k < i + 4:
                nums = lines[k].split()
                if len(nums) >= 4 and all(_is_float(v) for v in nums[:4]):
                    time, energy = ffloat(nums[0]), ffloat(nums[2])
                    break
                k += 1
            i = k + 1
            continue
        if _IRC_COORDS.search(line):
            symbols, coords = [], []
            i += 1
            while i < n:
                parts = lines[i].split()
                if len(parts) < 4 or not all(_is_float(v) for v in parts[:4]):
                    break
                symbols.append(element("X", ffloat(parts[0])))
                coords.append([ffloat(v) * BOHR_TO_ANGSTROM for v in parts[1:4]])
                i += 1
            if symbols:
                note = f"t = {time:g} fs" if time is not None else ""
                frames.append(Frame(Molecule(symbols, coords), 0, len(frames) + 1, energy, "md",
                                    note))
            time = energy = None
            continue
        i += 1
    job = Job(stem(name), program="gamess", title="MD/DRC trajectory")
    return finish(name, frames, [job], "GAMESS trajectory", fmt="gamess-irc")


_TRJ_PACKET = "===== MD DATA PACKET ====="


def _detect_trj(head, name):
    return 50 if _TRJ_PACKET in head and "QM PARTICLE COORDINATES" in head else 0


@reader("gamess-trj", "GAMESS MD trajectory (.trj)", (".trj",), _detect_trj)
def parse_gamess_trj(text, name="gamess.trj"):
    """GAMESS $MD trajectory: packets with time, potential energy (kcal/mol) and the
    QM particle coordinates (Angstrom)."""
    lines = text.splitlines()
    frames = []
    i, n = 0, len(lines)
    time = energy = None
    while i < n:
        line = lines[i]
        if _TRJ_PACKET in line:
            time = energy = None
        elif line.startswith("TTOTAL="):
            m = re.match(r"TTOTAL=\s*(\S+)", line)
            time = ffloat(m.group(1)) if m and _is_float(m.group(1)) else None
        elif line.startswith("POT. E="):
            m = re.match(r"POT\. E=\s*(\S+)\s*KCAL", line)
            if m and _is_float(m.group(1)):
                energy = ffloat(m.group(1)) * KCAL_TO_HARTREE
        elif "QM PARTICLE COORDINATES" in line:
            symbols, coords, _, i = _read_rows(lines, i + 1, 1.0)
            if symbols:
                note = f"t = {time:g} fs" if time is not None else ""
                frames.append(Frame(Molecule(symbols, coords), 0, len(frames) + 1, energy, "md",
                                    note))
            continue
        i += 1
    job = Job(stem(name), program="gamess", title="MD trajectory")
    return finish(name, frames, [job], "GAMESS trajectory", fmt="gamess-trj")
