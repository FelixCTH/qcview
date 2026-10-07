"""MOPAC output (.out), archive (.arc) and input (.mop/.dat) files.

Energies: MOPAC's headline number is the heat of formation (kcal/mol), which is not a total
energy and cannot be compared with ab-initio numbers. Frames therefore carry the
"TOTAL ENERGY = ... EV" value converted to Hartree; the heat of formation is kept in the
frame note.

This module also holds two small helpers shared by the other "misc program" readers
(``FrameList`` and ``zmat_to_cartesian``); they are candidates for ``_common.py``.
"""

from __future__ import annotations

import math
import re

from . import reader
from ._common import (EV_TO_HARTREE, Frame, Job, Molecule, ffloat, finish, same_geometry, stem,
                      symbol)
from ..geometry import GeometryError, add, cross, norm, scale, sub, unit


# ================================================================ shared helpers

_KIND_RANK = {"input": 0, "geometry": 0, "frame": 0, "xyz": 0,
              "opt-cycle": 1, "scan": 1, "irc": 1, "md": 1, "final": 2}


class FrameList:
    """Ordered frames; a geometry identical to the previous frame of the same job is merged
    into it (the more specific kind wins, a new energy overwrites).

    Frames added with ``lock=True`` (energy taken from an optimiser summary) keep their energy,
    and an optimisation/scan/IRC point never merges into a preceding "final" frame: a new
    optimisation that starts from a converged structure gets its own frames.
    """

    def __init__(self, tol=2e-5):
        self.frames = []
        self.tol = tol
        self._locked = set()

    def __len__(self):
        return len(self.frames)

    @property
    def last(self):
        return self.frames[-1] if self.frames else None

    def add(self, mol, job=0, kind="geometry", cycle=None, energy=None, note="", lock=False):
        if mol is None or not len(mol):
            return None
        last = self.last
        if (last is not None and last.job == job and same_geometry(last.molecule, mol, self.tol)
                and not (last.kind == "final" and _KIND_RANK.get(kind, 0) == 1)):
            if _KIND_RANK.get(kind, 0) > _KIND_RANK.get(last.kind, 0):
                last.kind, last.cycle = kind, cycle
                last.molecule = mol  # the more specific print is usually the more precise one
            if energy is not None and (lock or id(last) not in self._locked):
                last.energy = energy
            if lock:
                self._locked.add(id(last))
            if note and not last.note:
                last.note = note
            return last
        frame = Frame(mol, job, cycle, energy, kind, note)
        self.frames.append(frame)
        if lock:
            self._locked.add(id(frame))
        return frame

    def set_energy(self, energy, job=None, overwrite=True):
        """Give the latest frame (of ``job`` when given) an energy; locked frames keep theirs."""
        last = self.last
        if last is None or (job is not None and last.job != job):
            return
        if id(last) in self._locked and last.energy is not None:
            return
        if overwrite or last.energy is None:
            last.energy = energy


def _place(a, b, c, r, ang_deg, dih_deg):
    """Position of atom D with |D-A| = r, angle D-A-B, dihedral D-A-B-C (natural extension)."""
    bc = unit(sub(a, b))
    n = unit(cross(sub(b, c), bc))
    m = cross(n, bc)
    th, ph = math.radians(ang_deg), math.radians(dih_deg)
    d = [-r * math.cos(th), r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph)]
    return add(a, add(scale(bc, d[0]), add(scale(m, d[1]), scale(n, d[2]))))


def zmat_to_cartesian(rows):
    """Cartesian coordinates from Z-matrix rows ``(symbol, na, r, nb, angle, nc, dihedral)``.

    na/nb/nc are 0-based indices of earlier atoms (None where unused); angles in degrees.
    The first atom sits at the origin, the second on +z, the third in the xz plane.
    Returns (symbols, coords); raises ValueError on an inconsistent Z-matrix.
    """
    symbols, coords = [], []
    for i, (sym, na, r, nb, ang, nc, dih) in enumerate(rows):
        for ref in (na, nb, nc):
            if ref is not None and not 0 <= ref < i:
                raise ValueError(f"Z-matrix atom {i + 1} refers to atom {ref + 1}")
        try:
            if i == 0:
                p = [0.0, 0.0, 0.0]
            elif i == 1 or nb is None:
                p = add(coords[na], [0.0, 0.0, r])
            elif i == 2 or nc is None:
                a, b = coords[na], coords[nb]
                axis = sub(a, b)
                fake = add(b, [1.0, 0.0, 0.0] if norm(cross(axis, [1.0, 0.0, 0.0])) > 1e-6 * norm(axis)
                           else [0.0, 1.0, 0.0])
                p = _place(a, b, fake, r, ang, 0.0)
            else:
                p = _place(coords[na], coords[nb], coords[nc], r, ang, dih)
        except GeometryError:
            raise ValueError(f"Z-matrix atom {i + 1}: collinear reference atoms") from None
        symbols.append(sym)
        coords.append(p)
    return symbols, coords


# ================================================================ MOPAC output

_BANNER = re.compile(r"\*\*\s+MOPAC|\bMOPAC\s*20\d\d\b|MOPAC\s+\d+\.\d+|Stewart Computational Chemistry",
                     re.I)
_VERSION = re.compile(r"\b(MOPAC\s*(?:20\d\d|\d+\.\d+))(?:[,\s(]*Version:?\s*([\w.]+))?", re.I)
_TOTAL_E = re.compile(r"^\s*TOTAL ENERGY\s*=\s*(-?\d+\.\d+)\s*EV", re.I)
_HOF = re.compile(r"FINAL HEAT OF FORMATION\s*=\s*(-?\d+\.\d+)\s*KCAL", re.I)
_CHARGE_KW = re.compile(r"(?<![\w.])CHARGE\s*=\s*([+-]?\d+)", re.I)
_MULT_WORDS = {"SINGLET": 1, "DOUBLET": 2, "TRIPLET": 3, "QUARTET": 4, "QUINTET": 5,
               "SEXTET": 6, "SEPTET": 7, "OCTET": 8, "NONET": 9}
_METHODS = ("PM7", "PM6-D3H4X", "PM6-D3H4", "PM6-DH+", "PM6-DH2", "PM6-D3", "PM6", "PM3", "AM1",
            "RM1", "MNDOD", "MNDO", "PM5", "MINDO/3", "PM7-TS")
_CONVERGED = re.compile(r"GRADIENT\s*=\s*[\d.]+\s*IS LESS THAN CUTOFF|GEOMETRY OPTIMISED|"
                        r"TEST ON GRADIENT SATISFIED|HERBERTS TEST WAS SATISFIED|"
                        r"PETERS TEST SATISFIED|GRADIENT TEST PASSED", re.I)


def _detect_out(head, name):
    first = head[:20000]
    if _BANNER.search(first) and ("CARTESIAN COORDINATES" in head or "TOTAL ENERGY" in head
                                  or "FINAL GEOMETRY OBTAINED" in head):
        return 100
    return 0


def _parse_cart_block(lines, i):
    """Rows after a 'CARTESIAN COORDINATES' header: '  1  C  x y z' (optionally with a
    'NO. ATOM X Y Z' header). Returns (Molecule, next index)."""
    n = len(lines)
    i += 1
    symbols, coords = [], []
    while i < n:
        parts = lines[i].split()
        if not parts:
            if symbols:
                break
            i += 1
            continue
        if parts[0].upper().startswith("NO") or parts[0].upper() == "ATOM":
            i += 1
            continue
        if len(parts) >= 5 and parts[0].isdigit():
            try:
                xyz = [ffloat(v) for v in parts[2:5]]
            except ValueError:
                break
            sym = symbol(parts[1])
            if parts[1].upper() not in ("XX", "X", "TV", "+") and sym != "X":
                symbols.append(sym)
                coords.append(xyz)
            i += 1
            continue
        break
    return Molecule(symbols, coords), i


def _looks_like_keywords(s):
    up = s.upper()
    return bool(_CHARGE_KW.search(up) or re.search(r"(?<![\w-])(1SCF|XYZ|PRECISE|GNORM|EF|TS|FORCE|UHF|"
                                                   r"MOZYME|BONDS|GRAPHF?|AUX|SINGLET|DOUBLET|TRIPLET)(?![\w-])", up)
                or any(re.search(rf"(?<![\w-]){re.escape(m)}(?![\w-])", up) for m in _METHODS))


def _keywords_info(text):
    """charge, multiplicity, method from a MOPAC keyword string."""
    up = text.upper()
    m = _CHARGE_KW.search(up)
    charge = int(m.group(1)) if m else None
    mult = None
    for word, value in _MULT_WORDS.items():
        if re.search(rf"(?<![\w-]){word}(?![\w-])", up):
            mult = value
            break
    method = next((meth for meth in _METHODS if re.search(rf"(?<![\w-]){re.escape(meth)}(?![\w-])", up)),
                  None)
    return charge, mult, method


@reader("mopac-out", "MOPAC output", (".out", ".log"), _detect_out)
def parse_mopac_output(text, name="mopac.out"):
    lines = text.splitlines()
    frames = FrameList()
    version = ""
    keywords = ""
    pending_energy = None
    hof = None
    converged = False
    rhf_closed = None
    prev_stars = False
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not version:
            m = _VERSION.search(line)
            if m and ("**" in line or "Version" in line or "MOPAC" in s[:12]):
                version = m.group(1).replace("  ", " ")
                if m.group(2):
                    version += f" (version {m.group(2)})"
        if s.startswith("CARTESIAN COORDINATES"):
            mol, i = _parse_cart_block(lines, i)
            if len(mol):
                frames.add(mol, kind="geometry", energy=pending_energy,
                           note=(f"ΔHf = {hof:.3f} kcal/mol" if hof is not None and pending_energy is not None
                                 else ""))
                pending_energy = None
            continue
        if s.startswith("FINAL GEOMETRY OBTAINED"):
            mol, i = _arc_geometry(lines, i + 1)
            if len(mol):
                frames.add(mol, kind="geometry", energy=pending_energy)
                pending_energy = None
            continue
        m = _TOTAL_E.match(line)
        if m:
            pending_energy = float(m.group(1)) * EV_TO_HARTREE
        else:
            m = _HOF.search(line)
            if m:
                hof = float(m.group(1))
            elif _CONVERGED.search(line):
                converged = True
            elif "RHF CALCULATION" in line:
                rhf_closed = "SINGLY OCCUPIED" not in line
            elif "OPEN SHELL" in line.upper() or "SINGLY OCCUPIED" in line:
                rhf_closed = False
            elif (not keywords and s and prev_stars and not s.startswith("*")
                  and "CALCULATION" not in s.upper() and _looks_like_keywords(s)):
                keywords = s
        # the keyword echo follows the line of asterisks closing the keyword explanations
        prev_stars = (bool(s) and set(s) == {"*"} and len(s) > 20) or (prev_stars and not s)
        i += 1

    fl = frames.frames
    if pending_energy is not None and fl:
        if fl[-1].energy is None:
            fl[-1].energy = pending_energy
            if hof is not None and not fl[-1].note:
                fl[-1].note = f"ΔHf = {hof:.3f} kcal/mol"
    charge, mult, method = _keywords_info(keywords)
    if charge is None:
        m = re.search(r"CHARGE ON SYSTEM\s*=\s*([+-]?\d+)", text)
        charge = int(m.group(1)) if m else (0 if keywords else None)
    if mult is None and rhf_closed:
        mult = 1
    is_opt = not re.search(r"(?<![\w-])(1SCF|FORCE|THERMO)(?![\w-])", keywords.upper())
    if len(fl) >= 2:
        fl[0].kind = "input"
        if is_opt:
            fl[-1].kind = "final"
    job = Job(stem(name), [], charge, mult, converged or not is_opt, "mopac",
              keywords or method, None)
    return finish(name, fl, [job], version or "MOPAC", fmt="mopac-out")


# ================================================================ geometry in MOPAC input format

_FLAG = re.compile(r"^[+-]?[01]$|^T$", re.I)


def _atom_tokens(line):
    """Parse one MOPAC geometry line -> (symbol_token, values[3], conn[3]) or None."""
    parts = line.split()
    if len(parts) < 4:
        return None
    label = parts[0]
    rest = parts[1:]
    try:
        if len(rest) >= 6 and all(_FLAG.match(rest[k]) for k in (1, 3, 5)):
            vals = [ffloat(rest[0]), ffloat(rest[2]), ffloat(rest[4])]
            conn_tokens = rest[6:9]
        else:
            vals = [ffloat(v) for v in rest[0:3]]
            conn_tokens = rest[3:6]
        conn = [int(c) for c in conn_tokens] if len(conn_tokens) == 3 else [0, 0, 0]
    except ValueError:
        return None
    if not (label[0].isalpha() or label[0].isdigit()):
        return None
    return label, vals, conn


def _label_symbol(label):
    base = label.split("(")[0]
    up = base.upper()
    if up in ("XX", "X", "TV", "+", "-"):
        return "X"
    return symbol(base)


def _mopac_geometry(rows):
    """Molecule from MOPAC geometry rows (Cartesian or internal coordinates)."""
    if not rows:
        return Molecule([], [])
    internal = any(c[0] > 0 for _, _, c in rows)
    if not internal:
        symbols, coords = [], []
        for label, vals, _ in rows:
            sym = _label_symbol(label)
            if sym != "X":
                symbols.append(sym)
                coords.append(vals)
        return Molecule(symbols, coords)
    zrows = []
    for i, (label, vals, conn) in enumerate(rows):
        na, nb, nc = (c - 1 if c > 0 else None for c in conn)
        if i >= 1 and na is None:
            na = i - 1
        if i >= 2 and nb is None:
            nb = next(k for k in range(i - 1, -1, -1) if k != na)
        if i >= 3 and nc is None:
            nc = next(k for k in range(i - 1, -1, -1) if k not in (na, nb))
        zrows.append((_label_symbol(label), na, vals[0], nb, vals[1], nc, vals[2]))
    symbols, coords = zmat_to_cartesian(zrows)
    keep = [k for k, s in enumerate(symbols) if s != "X"]
    return Molecule([symbols[k] for k in keep], [coords[k] for k in keep])


def _header_length(lines, start):
    """Number of keyword/title/comment lines before the geometry of a MOPAC data set."""
    n = 3
    if start < len(lines) and "+" in lines[start].split("*")[0]:
        n += 1
        if start + 1 < len(lines) and "+" in lines[start + 1]:
            n += 1
    return n


def _read_rows(lines, i):
    rows = []
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            break
        parsed = _atom_tokens(s)
        if parsed is None:
            break
        rows.append(parsed)
        i += 1
    return rows, i


def _arc_geometry(lines, i):
    """Geometry following 'FINAL GEOMETRY OBTAINED' in an .arc/.out file."""
    while i < len(lines) and not lines[i].strip():
        i += 1
    start = i
    i = start + _header_length(lines, start)
    # tolerate unusual header lengths: move to the first line that parses as an atom
    probe = start + 1
    while i < len(lines) and _atom_tokens(lines[i]) is None and probe < start + 6:
        i += 1
        probe += 1
    rows, i = _read_rows(lines, i)
    return _mopac_geometry(rows), i


def _detect_arc(head, name):
    return 60 if "FINAL GEOMETRY OBTAINED" in head and "TOTAL ENERGY" in head else 0


@reader("mopac-arc", "MOPAC archive", (".arc",), _detect_arc)
def parse_mopac_arc(text, name="mopac.arc"):
    lines = text.splitlines()
    energy = None
    version = ""
    for line in lines:
        m = _TOTAL_E.match(line)
        if m:
            energy = float(m.group(1)) * EV_TO_HARTREE
        if not version:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)
    hof = None
    m = _HOF.search(text)
    if m:
        hof = float(m.group(1))
    frames = []
    keywords = ""
    for k, line in enumerate(lines):
        if line.strip().startswith("FINAL GEOMETRY OBTAINED"):
            j = k + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            keywords = lines[j].strip() if j < len(lines) else ""
            mol, _ = _arc_geometry(lines, k + 1)
            if len(mol):
                frames.append(Frame(mol, 0, None, energy, "final",
                                    f"ΔHf = {hof:.3f} kcal/mol" if hof is not None else ""))
    charge, mult, method = _keywords_info(keywords)
    job = Job(stem(name), [], charge, mult, True, "mopac", keywords or method)
    return finish(name, frames, [job], version or "MOPAC", fmt="mopac-arc")


def _detect_input(head, name):
    lines = head.splitlines()
    if len(lines) < 4:
        return 0
    charge, mult, method = _keywords_info(lines[0])
    if method is None and not re.search(r"\b(1SCF|XYZ|PRECISE|GNORM|CHARGE=)", lines[0].upper()):
        return 0
    start = _header_length(lines, 0)
    rows, _ = _read_rows(lines, start)
    return 30 if rows else 0


@reader("mopac-inp", "MOPAC input", (".mop", ".dat"), _detect_input)
def parse_mopac_input(text, name="mopac.mop"):
    lines = text.splitlines()
    start = _header_length(lines, 0)
    rows, _ = _read_rows(lines, start)
    mol = _mopac_geometry(rows)
    charge, mult, method = _keywords_info(lines[0] if lines else "")
    title = lines[start - 2].strip() if start >= 2 and len(lines) > start - 2 else None
    job = Job(stem(name), lines, charge, mult, False, "mopac", lines[0].strip() if lines else None,
              title or None)
    return finish(name, [Frame(mol, 0, None, None, "input")], [job], "MOPAC input", fmt="mopac-inp")
