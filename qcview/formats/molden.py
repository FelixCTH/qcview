"""Molden files: [Atoms] (Angs/AU), optimisation history from [GEOCONV] + [GEOMETRIES] (XYZ).
[FR-COORD] (normal-mode geometry, Bohr) is only used when nothing else holds a geometry."""

from __future__ import annotations

import re

from . import reader
from .cif import robust
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, same_geometry, stem, symbol

_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")


def _detect(head, name):
    for line in head.splitlines()[:20]:
        if line.strip():
            return 100 if re.match(r"^\s*\[molden format\]", line, re.I) else 0
    return 0


def _sections(lines):
    """[(name lower, header rest, body lines)] in file order."""
    out = []
    for line in lines:
        m = _SECTION.match(line)
        if m and not re.match(r"^\s*\[\s*-?\d", line):
            out.append((m.group(1).strip().lower(), m.group(2).strip(), []))
        elif out:
            out[-1][2].append(line)
    return out


def _atoms(body, unit_text):
    unit = BOHR_TO_ANGSTROM if re.search(r"\bau\b|bohr", unit_text, re.I) else 1.0
    syms, coords = [], []
    for line in body:
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 6:
            raise ValueError(f"bad [Atoms] line {line.strip()!r}")
        try:
            z = int(parts[2])
            xyz = [ffloat(p) * unit for p in parts[3:6]]
        except ValueError:
            raise ValueError(f"bad [Atoms] line {line.strip()!r}") from None
        sym = symbol(str(z)) if z > 0 else symbol(parts[0])
        syms.append(sym)
        coords.append(xyz)
    return Molecule(syms, coords)


def _xyz_blocks(body, unit=1.0):
    mols, i = [], 0
    body = [b for b in body]
    while i < len(body):
        if not body[i].strip():
            i += 1
            continue
        try:
            count = int(body[i].split()[0])
        except (ValueError, IndexError):
            break
        rows = body[i + 2:i + 2 + count]
        if len(rows) < count:
            break
        syms = [symbol(r.split()[0]) for r in rows]
        coords = [[ffloat(v) * unit for v in r.split()[1:4]] for r in rows]
        mols.append(Molecule(syms, coords))
        i += 2 + count
    return mols


def _geoconv(body):
    """{'energy': [...], 'max-force': [...], ...} from a [GEOCONV] section."""
    data, key = {}, None
    for line in body:
        s = line.strip()
        if not s:
            continue
        try:
            value = ffloat(s.split()[0])
        except ValueError:
            key = s.lower()
            data[key] = []
            continue
        if key is not None:
            data[key].append(value)
    return data


@reader("molden", "Molden file", (".molden", ".mold", ".molf", ".mol_den"), _detect)
@robust
def parse_molden(text, name="file.molden"):
    sections = _sections(text.splitlines())
    atoms = None
    geometries, conv, frcoord = [], {}, None
    title = None
    for sec, rest, body in sections:
        if sec == "atoms":
            atoms = _atoms(body, rest)
        elif sec == "geometries":
            if "zmat" in rest.lower():
                continue
            geometries = _xyz_blocks(body)
        elif sec == "geoconv":
            conv = _geoconv(body)
        elif sec == "fr-coord":
            syms, coords = [], []
            for line in body:
                parts = line.split()
                if len(parts) >= 4:
                    syms.append(symbol(parts[0]))
                    coords.append([ffloat(v) * BOHR_TO_ANGSTROM for v in parts[1:4]])
            if syms:
                frcoord = Molecule(syms, coords)
        elif sec == "title":
            title = " ".join(b.strip() for b in body if b.strip()) or None
    warnings = []
    frames = []
    energies = conv.get("energy", [])
    for k, mol in enumerate(geometries):
        e = energies[k] if k < len(energies) else None
        frames.append(Frame(mol, 0, k + 1, e, "opt-cycle"))
    if geometries and energies and len(energies) != len(geometries):
        warnings.append(f"[GEOCONV] lists {len(energies)} energies for {len(geometries)} geometries.")
    if atoms is not None and len(atoms):
        if not frames or not same_geometry(frames[-1].molecule, atoms, 1e-4):
            frames.append(Frame(atoms, 0, None, None, "geometry"))
    if not frames and frcoord is not None:
        frames.append(Frame(frcoord, 0, None, None, "geometry"))
        warnings.append("Geometry taken from [FR-COORD].")
    if len(frames) == 1:
        frames[0].cycle = None
        if frames[0].kind == "opt-cycle":
            frames[0].kind = "geometry"
    job = Job(stem(name), program="molden", title=title)
    return finish(name, frames, [job], "Molden", warnings, "molden")
