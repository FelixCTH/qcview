"""MDL molfiles / SD files (V2000 and V3000) and Tripos MOL2 files."""

from __future__ import annotations

import re

from . import reader
from ._common import KCAL_TO_HARTREE, EV_TO_HARTREE, Frame, Job, Molecule, ffloat, finish, stem, symbol
from ..elements import is_element
from .cif import robust, PERIODIC_WARNING, cell_from_parameters

KJ_TO_HARTREE = KCAL_TO_HARTREE / 4.184

_COUNTS_V = re.compile(r"^\s*\d+\s*\d+.*\bV[23]000\s*$")
_COUNTS = re.compile(r"^[ \d]{3}[ \d]{3}")
_TITLE_ENERGY = re.compile(r"\b(?:energy|E)\s*[=:]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*"
                           r"(kcal/mol|kcal|kj/mol|kj|ev|hartree|a\.u\.|au|eh)?", re.I)


def _mdl_symbol(tok):
    tok = tok.strip()
    if tok in ("D", "T"):
        return "H"
    s = symbol(tok)
    return s if is_element(s) and s.lower() == tok.lower() else "X"


def _counts_line_ok(line):
    if _COUNTS_V.match(line):
        return True
    if not _COUNTS.match(line):
        return False
    try:
        int(line[0:3])
        int(line[3:6])
    except ValueError:
        return False
    return True


def _atom_line_ok(line):
    try:
        [float(line[k:k + 10]) for k in (0, 10, 20)]
        return bool(line[31:34].strip()) and line[31:34].strip()[0].isalpha()
    except ValueError:
        parts = line.split()
        return len(parts) >= 4 and all(_isnum(p) for p in parts[:3]) and parts[3][:1].isalpha()


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _detect(head, name):
    lines = head.splitlines()
    if len(lines) < 4:
        return 0
    counts = lines[3]
    if _COUNTS_V.match(counts):
        return 60
    if _counts_line_ok(counts) and len(lines) > 4 and _atom_line_ok(lines[4]):
        return 50 if "M  END" in head else 30
    return 0


def _energy_from_title(title):
    m = _TITLE_ENERGY.search(title or "")
    if not m or not m.group(2):
        return None
    value, unit = float(m.group(1)), m.group(2).lower()
    if unit.startswith("kcal"):
        return value * KCAL_TO_HARTREE
    if unit.startswith("kj"):
        return value * KJ_TO_HARTREE
    if unit == "ev":
        return value * EV_TO_HARTREE
    return value


def _v2000(lines, start):
    """Parse a V2000 connection table from the counts line index; returns (Molecule, next)."""
    counts = lines[start]
    try:
        natoms, nbonds = int(counts[0:3]), int(counts[3:6])
    except ValueError:
        parts = counts.split()
        natoms, nbonds = int(parts[0]), int(parts[1])
    syms, coords = [], []
    i = start + 1
    for k in range(natoms):
        line = lines[i + k]
        try:
            xyz = [float(line[c:c + 10]) for c in (0, 10, 20)]
            sym = line[31:34]
            if not sym.strip():
                raise ValueError
        except ValueError:
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"line {i + k + 1}: bad atom line in molfile") from None
            try:
                xyz = [ffloat(p) for p in parts[:3]]
            except ValueError:
                raise ValueError(f"line {i + k + 1}: bad atom line in molfile") from None
            sym = parts[3]
        syms.append(_mdl_symbol(sym))
        coords.append(xyz)
    i += natoms
    bonds = set()
    for k in range(nbonds):
        line = lines[i + k]
        try:
            a, b = int(line[0:3]), int(line[3:6])
        except ValueError:
            parts = line.split()
            try:
                a, b = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                raise ValueError(f"line {i + k + 1}: bad bond line in molfile") from None
        if 1 <= a <= natoms and 1 <= b <= natoms and a != b:
            bonds.add((min(a, b) - 1, max(a, b) - 1))
    i += nbonds
    while i < len(lines) and not lines[i].startswith("M  END") and not lines[i].startswith("$$$$"):
        i += 1
    return Molecule(syms, coords, forced_bonds=bonds), i


def _v3000(lines, start):
    """Parse the V3000 CTAB after the counts line; returns (Molecule, next)."""
    logical, i = [], start + 1
    buf = ""
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.startswith("M  END"):
            break
        if not line.startswith("M  V30"):
            continue
        piece = line[6:].rstrip()
        if piece.endswith("-"):
            buf += piece[:-1]
            continue
        logical.append((buf + piece).strip())
        buf = ""
    syms, coords, index, bonds = [], [], {}, set()
    block = None
    for ln in logical:
        up = ln.upper()
        if up.startswith("BEGIN "):
            block = up.split()[1]
            continue
        if up.startswith("END "):
            block = None
            continue
        parts = ln.split()
        if block == "ATOM" and len(parts) >= 5:
            index[parts[0]] = len(syms)
            syms.append(_mdl_symbol(parts[1].strip('"')))
            coords.append([ffloat(p) for p in parts[2:5]])
        elif block == "BOND" and len(parts) >= 4:
            a, b = index.get(parts[2]), index.get(parts[3])
            if a is not None and b is not None and a != b:
                bonds.add((min(a, b), max(a, b)))
    if not syms:
        raise ValueError("V3000 molfile without atoms")
    return Molecule(syms, coords, forced_bonds=bonds), i


def _data_items(lines, i):
    """SD data items ('> <name>' followed by value lines) up to $$$$."""
    items = {}
    key = None
    while i < len(lines) and not lines[i].startswith("$$$$"):
        line = lines[i]
        if line.startswith(">"):
            m = re.search(r"<([^>]*)>", line)
            key = m.group(1) if m else line[1:].strip()
            items[key] = []
        elif key is not None and line.strip():
            items[key].append(line.strip())
        i += 1
    return items, i


def _energy_from_items(items):
    for key, vals in items.items():
        if not vals or "energy" not in key.lower():
            continue
        try:
            value = float(vals[0].split()[0])
        except (ValueError, IndexError):
            continue
        low = key.lower()
        if "kcal" in low:
            return value * KCAL_TO_HARTREE
        if "kj" in low:
            return value * KJ_TO_HARTREE
        if low.startswith("r_j_") or "hartree" in low:  # Jaguar properties are in Hartree
            return value
    return None


@reader("mdl", "MDL molfile / SD file", (".mol", ".sdf", ".sd", ".mdl"), _detect)
@robust
def parse_mdl(text, name="molecule.mol"):
    lines = text.splitlines()
    frames, warnings, titles = [], [], []
    i, n = 0, len(lines)
    while i < n:
        if not any(l.strip() for l in lines[i:i + 4]):
            break
        if i + 3 >= n:
            break
        title = lines[i].strip()
        counts = lines[i + 3]
        if not _counts_line_ok(counts):
            if frames:
                warnings.append(f"Stopped at line {i + 4}: not a molfile counts line.")
                break
            raise ValueError("line 4 is not an MDL counts line (natoms nbonds ... V2000/V3000)")
        try:
            if "V3000" in counts:
                mol, i = _v3000(lines, i + 3)
            else:
                mol, i = _v2000(lines, i + 3)
        except IndexError:
            if frames:
                warnings.append("Last record is truncated and was skipped.")
                break
            raise ValueError("molfile ends inside the connection table") from None
        items, i = _data_items(lines, i + 1 if i < n and lines[i].startswith("M  END") else i)
        energy = _energy_from_items(items)
        if energy is None:
            energy = _energy_from_title(title)
        frames.append(Frame(mol, 0, len(frames) + 1, energy, "frame", title))
        titles.append(title)
        i += 1  # skip $$$$
    if not frames:
        raise ValueError("no molecule records found")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle, frames[0].note = "geometry", None, ""
    job = Job(stem(name), program="mdl", title=titles[0] or None)
    return finish(name, frames, [job], "MDL molfile" if len(frames) == 1 else "MDL SD file",
                  warnings, "mdl")


# ---------------------------------------------------------------- Tripos MOL2

def _detect_mol2(head, name):
    return 60 if re.search(r"^@<TRIPOS>(MOLECULE|ATOM)", head, re.M) else 0


def _mol2_symbol(atom_type, atom_name):
    base = atom_type.split(".")[0]
    s = symbol(base) if base else "X"
    if is_element(s) and s.lower() == base.lower():
        return s
    s = symbol(atom_name)
    return s if is_element(s) else "X"


@reader("mol2", "Tripos MOL2", (".mol2", ".ml2", ".sy2"), _detect_mol2)
@robust
def parse_mol2(text, name="molecule.mol2"):
    lines = text.splitlines()
    records = []  # (title, atoms rows, bond rows, crysin)
    section = None
    for line in lines:
        s = line.strip()
        if s.startswith("@<TRIPOS>"):
            section = s[9:].upper()
            if section == "MOLECULE":
                records.append({"title": None, "atoms": [], "bonds": [], "crysin": None, "head": []})
            elif not records:
                records.append({"title": None, "atoms": [], "bonds": [], "crysin": None, "head": []})
            continue
        if not s or s.startswith("#") or not records:
            continue
        rec = records[-1]
        if section == "MOLECULE":
            rec["head"].append(s)
            if rec["title"] is None:
                rec["title"] = s
        elif section == "ATOM":
            rec["atoms"].append(s.split())
        elif section == "BOND":
            rec["bonds"].append(s.split())
        elif section == "CRYSIN" and rec["crysin"] is None:
            rec["crysin"] = s.split()
    frames, warnings = [], []
    for rec in records:
        if not rec["atoms"]:
            continue
        syms, coords, index = [], [], {}
        for parts in rec["atoms"]:
            if len(parts) < 5:
                raise ValueError(f"bad MOL2 atom line: {' '.join(parts)!r}")
            try:
                xyz = [ffloat(p) for p in parts[2:5]]
            except ValueError:
                raise ValueError(f"bad MOL2 atom line: {' '.join(parts)!r}") from None
            index[parts[0]] = len(syms)
            syms.append(_mol2_symbol(parts[5] if len(parts) > 5 else "", parts[1]))
            coords.append(xyz)
        bonds = set()
        for parts in rec["bonds"]:
            if len(parts) >= 3:
                a, b = index.get(parts[1]), index.get(parts[2])
                if a is not None and b is not None and a != b:
                    bonds.add((min(a, b), max(a, b)))
        cell = None
        if rec["crysin"] and len(rec["crysin"]) >= 6:
            try:
                p = [float(v) for v in rec["crysin"][:6]]
                if p[0] > 0 and p[1] > 0 and p[2] > 0 and not (p[0] == p[1] == p[2] == 1.0):
                    cell = cell_from_parameters(*p)
            except ValueError:
                pass
        frames.append(Frame(Molecule(syms, coords, forced_bonds=bonds, cell=cell), 0,
                            len(frames) + 1, None, "frame", rec["title"] or ""))
    if not frames:
        raise ValueError("no @<TRIPOS>ATOM records found")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle, frames[0].note = "geometry", None, ""
    if any(f.molecule.cell for f in frames):
        warnings.append(PERIODIC_WARNING)
    job = Job(stem(name), program="mol2", title=records[0]["title"])
    return finish(name, frames, [job], "Tripos MOL2", warnings, "mol2")
