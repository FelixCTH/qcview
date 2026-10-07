"""Protein Data Bank files (.pdb, .ent): ATOM/HETATM, MODEL/ENDMDL frames, CONECT bonds and
the CRYST1 cell."""

from __future__ import annotations

import re

from . import reader
from ._common import Frame, Job, Molecule, finish, stem
from ..elements import is_element, normalize_symbol
from .cif import robust, cell_from_parameters

def _detect(head, name):
    atoms = len(re.findall(r"^(ATOM  |HETATM)", head, re.M))
    if not atoms:
        return 0
    other = re.search(r"^(HEADER|CRYST1|COMPND|REMARK|MODEL |CONECT|SEQRES|TER   )", head, re.M)
    if other and atoms >= 1:
        return 50
    return 30 if atoms >= 2 else 20


def _element(line, record):
    """Element from columns 77-78, else from the atom name (columns 13-16)."""
    el = line[76:78].strip() if len(line) >= 77 else ""
    if el and el.isalpha():
        s = normalize_symbol(el)
        if is_element(s) and s.lower() == el.lower():
            return s
    name = line[12:16]
    if not name.strip():
        return "X"
    first, second = name[0], name[1:2]
    letters = re.sub(r"[^A-Za-z]", "", name)
    if not letters:
        return "X"
    if first == " " or first.isdigit():
        # element right-justified in columns 13-14 -> one-letter element in column 14
        s = normalize_symbol(letters[0])
        return s if is_element(s) else "X"
    # four-character names starting in column 13: two-letter element, or H with a long name
    two = (first + second).strip()
    if record == "ATOM  ":
        if first in "HhDd" and len(name.strip()) == 4:
            return "H"
        s = normalize_symbol(first)
        if is_element(s):
            return s
    if two.isalpha():
        s = normalize_symbol(two)
        if is_element(s) and s.lower() == two.lower():
            return s
    s = normalize_symbol(letters[0])
    return s if is_element(s) else "X"


def _serial(field):
    field = field.strip()
    if not field:
        return None
    try:
        return int(field)
    except ValueError:
        try:
            return int(field, 36)  # hybrid-36 serials of very large structures (approximate)
        except ValueError:
            return None


@reader("pdb", "Protein Data Bank", (".pdb", ".ent", ".pdbqt", ".brk"), _detect)
@robust
def parse_pdb(text, name="structure.pdb"):
    models = []  # [(symbols, coords, serial->index)]
    current = None
    conect = []
    cell = None
    title = None
    first_alt = None
    skipped_alt = 0
    for line in text.splitlines():
        rec = line[:6]
        if rec in ("ATOM  ", "HETATM"):
            if current is None:
                current = ([], [], {})
                models.append(current)
            alt = line[16:17]
            if alt.strip():
                if first_alt is None:
                    first_alt = alt
                if alt != first_alt:
                    skipped_alt += 1
                    continue
            try:
                xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            except ValueError:
                parts = line[30:].split()
                try:
                    xyz = [float(p) for p in parts[:3]]
                except (ValueError, IndexError):
                    raise ValueError(f"bad coordinates in {rec.strip()} record: {line.strip()!r}") from None
            serial = _serial(line[6:11])
            if serial is not None:
                current[2][serial] = len(current[0])
            current[0].append(_element(line, rec))
            current[1].append(xyz)
        elif rec == "MODEL ":
            current = ([], [], {})
            models.append(current)
        elif rec == "ENDMDL":
            current = None
        elif rec == "CONECT":
            ids = [_serial(line[k:k + 5]) for k in range(6, min(len(line), 31), 5)]
            ids = [x for x in ids if x is not None]
            if len(ids) >= 2:
                conect.append(ids)
        elif rec == "CRYST1" and cell is None:
            try:
                p = [float(line[6:15]), float(line[15:24]), float(line[24:33]),
                     float(line[33:40]), float(line[40:47]), float(line[47:54])]
                if not (p[0] <= 1.0 and p[1] <= 1.0 and p[2] <= 1.0):  # 1 1 1 = no cell (NMR, models)
                    cell = cell_from_parameters(*p)
            except (ValueError, IndexError):
                pass
        elif rec in ("COMPND", "TITLE ") and title is None:
            title = line[10:].strip() or None
    models = [m for m in models if m[0]]
    if not models:
        raise ValueError("no ATOM/HETATM records found")
    warnings = []
    frames = []
    for k, (syms, coords, index) in enumerate(models):
        bonds = set()
        for ids in conect:
            a = index.get(ids[0])
            for other in ids[1:]:
                b = index.get(other)
                if a is not None and b is not None and a != b:
                    bonds.add((min(a, b), max(a, b)))
        frames.append(Frame(Molecule(syms, coords, forced_bonds=bonds,
                                     cell=[r[:] for r in cell] if cell else None),
                            0, k + 1, None, "frame", f"MODEL {k + 1}"))
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle, frames[0].note = "geometry", None, ""
    if skipped_alt:
        warnings.append(f"{skipped_alt} atoms with alternate locations other than "
                        f"'{first_alt}' were skipped.")
    if "X" in frames[0].molecule.symbols:
        warnings.append("Some elements could not be determined from the atom names (shown as X).")
    if cell:
        warnings.insert(0, "CRYST1 cell shown; the atoms are the deposited coordinates "
                           "(not folded into the cell), and bonds across cell boundaries are not drawn.")
    job = Job(stem(name), program="pdb", title=title)
    return finish(name, frames, [job], "PDB", warnings, "pdb")
