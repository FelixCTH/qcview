"""Dalton output (.out) and molecule input (.mol).

.mol: BASIS/ATOMBASIS/INTGRL header, two title lines, an option line (Atomtypes=, Charge=,
Angstrom, Generators=, Nosymmetry; or the old fixed format), then per atom type a
"Charge=Z Atoms=n" line followed by Cartesian rows (Bohr unless "Angstrom"). Symmetry
generators (X, Y, XY, ...) are expanded to the full set of atoms. Z-matrix input ("ZMAT",
distances in Angstrom) is converted to Cartesian.

Output: HERMIT "Cartesian Coordinates" list, "Molecular geometry (au)", "Next geometry",
"Final geometry" and .WALK "Cartesian coordinates (au)" blocks (Bohr unless the header says
angstrom). Energies from the SIRIUS "Final ... energy:" and ABACUS "Total energy ... au"
lines. The solvent cavity pseudo-atom "cav" is dropped.
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, stem, symbol
from ..elements import SYMBOLS
from .mopac import FrameList, zmat_to_cartesian

_BANNER = re.compile(r"DALTON\s*-\s*An\s+electronic\s+structure\s+program|This is output from DALTON",
                     re.I)
_VERSION = re.compile(r"Release\s+(?:Dalton)?\s*(\d[\w.]*(?:\s+rev\.\s*\d+)?)", re.I)
_GEOM_HEADERS = ("Molecular geometry", "Next geometry", "Final geometry", "Cartesian coordinates (au)",
                 "Cartesian coordinates (bohr)", "Cartesian coordinates (angstrom)")
_ENERGY = re.compile(r"^@?\s*(?:Final\s+(?:HF|DFT|MCSCF|SCF|KS-DFT|CASSCF|RASSCF|MP2)\s+energy:|"
                     r"Total\s+(?:MP2|CC2|CCSD|CCSD\(T\)|CC3|CCSDT)\s+energy:|"
                     r"Total energy\s+(?=-?\d+\.\d+\s+au))\s*(-?\d+\.\d+)", re.I)
_WALK_E = re.compile(r"^@?\s*Energy at current point:\s*(-?\d+\.\d+)")
_CHARGE = re.compile(r"^@?\s*Total charge of the molecule\s+(-?\d+)")
_MULT = re.compile(r"^@?\s*Spin multiplicity(?: and 2 M_S)?\s+(\d+)")
_HERMIT_ROW = re.compile(r"^\s*\d+\s+(?:(\S.*?)\s+)?([xyz])\s+(-?\d+\.\d+)\s*$")


def _detect_output(head, name):
    return 100 if _BANNER.search(head) else 0


def _is_cavity(label):
    return label.lower().startswith("cav")


def _geom_rows(lines, i, unit):
    """Rows 'label [symmetry-index] x y z' after a geometry header line."""
    n = len(lines)
    i += 1
    symbols, coords = [], []
    started = False
    while i < n:
        s = lines[i].strip()
        if not s or set(s) <= {"-", "="}:
            if started:
                break
            i += 1
            continue
        parts = s.split()
        if not started and len(parts) == 1 and parts[0].isdigit():
            i += 1  # atom count line of the xyz-format block
            continue
        if len(parts) < 4 or not parts[0][0].isalpha():
            break
        try:
            xyz = [ffloat(v) * unit for v in parts[-3:]]
        except ValueError:
            break
        started = True
        if not _is_cavity(parts[0]):
            symbols.append(symbol(parts[0]))
            coords.append(xyz)
        i += 1
    return Molecule(symbols, coords), i


def _hermit_coordinates(lines, i):
    """HERMIT 'Cartesian Coordinates' listing: one coordinate per line (Bohr)."""
    n = len(lines)
    total = None
    i += 1
    symbols, coords = [], []
    current = None
    misses = 0
    while i < n:
        s = lines[i]
        if total is None:
            m = re.search(r"Total number of coordinates:\s*(\d+)", s)
            if m:
                total = int(m.group(1))
        m = _HERMIT_ROW.match(s)
        if m:
            misses = 0
            label, axis, value = m.group(1), m.group(2), ffloat(m.group(3)) * BOHR_TO_ANGSTROM
            if axis == "x":
                lab = (label or "X").split()[0]
                current = [lab, [value, None, None]]
                symbols.append(current)
            elif current is not None:
                current[1]["xyz".index(axis)] = value
            if total is not None and len(symbols) * 3 >= total and axis == "z":
                i += 1
                break
        elif s.strip() and not s.strip().startswith("Total number") and set(s.strip()) != {"-"}:
            misses += 1
            if symbols or misses > 3:
                break
        i += 1
    labels, xyz = [], []
    for lab, c in symbols:
        if None in c or _is_cavity(lab):
            continue
        labels.append(symbol(lab))
        xyz.append(c)
    return Molecule(labels, xyz), i


@reader("dalton", "Dalton output", (".out", ".log"), _detect_output)
def parse_dalton_output(text, name="dalton.out"):
    lines = text.splitlines()
    frames = FrameList()
    version = ""
    charge = mult = None
    converged = False
    optimisation = False
    final_next = False
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not version:
            m = _VERSION.search(line)
            if m and "DALTON" in line.upper():
                version = re.sub(r"\s+", " ", m.group(1))
        if s.startswith("Cartesian Coordinates") and "(" not in s or s.startswith("Cartesian Coordinates (a.u.)"):
            mol, i = _hermit_coordinates(lines, i)
            frames.add(mol, kind="geometry")
            continue
        header = next((h for h in _GEOM_HEADERS if s.startswith(h)), None)
        if header:
            unit = 1.0 if "angstrom" in s.lower() else BOHR_TO_ANGSTROM
            mol, j = _geom_rows(lines, i, unit)
            if len(mol):
                kind = "final" if (header == "Final geometry" or final_next) else "geometry"
                frames.add(mol, kind=kind)
                final_next = False
                i = j
                continue
        elif s.startswith("! Final geometry !"):
            final_next = True
            converged = True
        elif "Optimization Control Center" in s or "Geometry walk iteration" in s \
                or "Commencing geometry optimization" in s:
            optimisation = True
        elif s.startswith("Geometry converged in"):
            converged = True
        else:
            m = _ENERGY.match(line)
            if m:
                frames.set_energy(float(m.group(1)))
            else:
                m = _WALK_E.match(line)
                if m:
                    frames.set_energy(float(m.group(1)))
                elif charge is None and _CHARGE.match(line):
                    charge = int(_CHARGE.match(line).group(1))
                elif mult is None and _MULT.match(line):
                    mult = int(_MULT.match(line).group(1))
        i += 1

    fl = frames.frames
    if optimisation:
        k = 0
        for f in fl:
            if f.kind == "geometry":
                k += 1
                f.kind, f.cycle = "opt-cycle", k
        # a "Final geometry" printed before the last iteration: keep only the last one final
        finals = [f for f in fl if f.kind == "final"]
        for f in finals[:-1]:
            k += 1
            f.kind = "opt-cycle"
    job = Job(stem(name), [], charge, mult, converged, "dalton")
    program = f"Dalton {version}" if version else "Dalton"
    return finish(name, fl, [job], program, fmt="dalton")


# ---------------------------------------------------------------- .mol input

_KEYVAL = re.compile(r"(\w+)\s*=\s*([^\s=]+)")


def _symmetry_ops(generators):
    """All sign-flip operations generated by axis strings like 'X', 'XY', 'XYZ'."""
    gens = [frozenset(g.upper()) & set("XYZ") for g in generators]
    ops = {frozenset()}
    changed = True
    while changed:
        changed = False
        for op in list(ops):
            for g in gens:
                new = op ^ g
                if new not in ops:
                    ops.add(new)
                    changed = True
    return sorted(ops, key=lambda o: (len(o), sorted(o)))


def _apply_symmetry(coords, ops):
    out = []
    for xyz in coords:
        images = []
        for op in ops:
            p = [-v if ax in op else v for v, ax in zip(xyz, "XYZ")]
            if all(max(abs(a - b) for a, b in zip(p, q)) > 1e-6 for q in images):
                images.append(p)
        out.extend(images)
    return out


def _parse_options(line):
    """(atomtypes, charge, angstrom, generators) from a .mol option line (new or old style)."""
    up = line.upper()
    kv = {k.upper(): v for k, v in _KEYVAL.findall(line)}
    angstrom = bool(re.search(r"\bANGSTROM\b", up))
    generators = []
    if "ATOMTYPES" in kv:
        atomtypes = int(ffloat(kv["ATOMTYPES"]))
        charge = int(ffloat(kv["CHARGE"])) if "CHARGE" in kv else None
        m = re.search(r"GENERATORS\s*=\s*(\d+)((?:\s+[XYZ]+)*)", up)
        if m:
            generators = m.group(2).split()[:int(m.group(1))]
        return atomtypes, charge, angstrom, generators
    parts = line.split()
    # old fixed format: [A] NTYPES NSYMOP gen1 gen2 ... [threshold]
    if parts and parts[0].upper() in ("A", "C", "AC", "CA"):
        angstrom = angstrom or "A" in parts[0].upper()
        parts = parts[1:]
    try:
        atomtypes = int(parts[0])
    except (IndexError, ValueError):
        return None, None, angstrom, []
    try:
        nsym = int(parts[1])
        generators = [p for p in parts[2:2 + nsym] if re.fullmatch(r"[XYZxyz]+", p)]
    except (IndexError, ValueError):
        pass
    return atomtypes, None, angstrom, generators


def _type_line(line):
    """(nuclear charge, atom count) of an atom-type line, or None."""
    kv = {k.upper(): v for k, v in _KEYVAL.findall(line)}
    try:
        if "CHARGE" in kv and "ATOMS" in kv:
            return ffloat(kv["CHARGE"]), int(kv["ATOMS"])
        parts = line.split()
        if len(parts) >= 2 and "=" not in line:
            z = ffloat(parts[0])
            count = int(parts[1])
            if parts[0].replace(".", "", 1).isdigit():
                return z, count
    except ValueError:
        pass
    return None


def _element(z, label):
    zi = int(round(z))
    if 0 < zi < len(SYMBOLS) and abs(z - zi) < 1e-6:
        return SYMBOLS[zi]
    return symbol(label)


def _parse_zmat(lines, i):
    rows = []
    while i < len(lines):
        parts = lines[i].split()
        if not parts or parts[0].startswith("%") or not parts[0][0].isalpha():
            break
        k = len(rows)
        nref = min(k, 3)
        try:
            refs = parts[2:2 + 2 * nref]
            vals = [(int(refs[2 * r]) - 1, ffloat(refs[2 * r + 1])) for r in range(nref)]
        except (ValueError, IndexError):
            break
        vals += [(None, 0.0)] * (3 - nref)
        rows.append((symbol(parts[0]), vals[0][0], vals[0][1], vals[1][0], vals[1][1],
                     vals[2][0], vals[2][1]))
        i += 1
    symbols, coords = zmat_to_cartesian(rows)
    return Molecule(symbols, coords)


def _detect_mol(head, name):
    lines = head.splitlines()
    if not lines or lines[0].strip().upper() not in ("BASIS", "ATOMBASIS", "INTGRL"):
        return 0
    if re.search(r"ATOMTYPES\s*=|Charge\s*=\s*[\d.]+\s+Atoms\s*=|Atoms\s*=\s*\d+\s+Charge\s*=|^\s*ZMAT\s*$",
                 head, re.I | re.M):
        return 60
    return 30


@reader("dalton-mol", "Dalton molecule input", (".mol", ".dalmol"), _detect_mol)
def parse_dalton_mol(text, name="molecule.mol"):
    lines = text.splitlines()
    if not lines:
        raise ValueError("empty Dalton .mol file")
    first = lines[0].strip().upper()
    i = 2 if first == "BASIS" else 1
    title = " ".join(l.strip() for l in lines[i:i + 2]).strip() or None
    i += 2
    for k in range(i, min(i + 4, len(lines))):
        if lines[k].strip().upper() == "ZMAT":
            mol = _parse_zmat(lines, k + 1)
            return finish(name, [Frame(mol, 0, None, None, "input")],
                          [Job(stem(name), lines, program="dalton", title=title)], "Dalton input",
                          fmt="dalton-mol")
    if i >= len(lines):
        raise ValueError("Dalton .mol file has no option line")
    atomtypes, charge, angstrom, generators = _parse_options(lines[i])
    i += 1
    unit = 1.0 if angstrom else BOHR_TO_ANGSTROM
    ops = _symmetry_ops(generators) if generators else [frozenset()]
    symbols, coords = [], []
    types_read = 0
    n = len(lines)
    while i < n and (atomtypes is None or types_read < atomtypes):
        s = lines[i].strip()
        if not s or s.startswith("!") or s.startswith("#"):
            i += 1
            continue
        if s.startswith("%") or s.upper().startswith("ZMAT"):
            break
        t = _type_line(s)
        if t is None:
            i += 1
            continue
        z, count = t
        types_read += 1
        i += 1
        got = 0
        while i < n and got < count:
            parts = lines[i].split()
            if not parts:
                i += 1
                continue
            if len(parts) < 4 or not parts[0][0].isalpha():
                break
            try:
                xyz = [ffloat(v) * unit for v in parts[1:4]]
            except ValueError:
                break
            for p in _apply_symmetry([xyz], ops):
                symbols.append(_element(z, parts[0]))
                coords.append(p)
            got += 1
            i += 1
    mol = Molecule(symbols, coords)
    job = Job(stem(name), lines, charge, None, False, "dalton", None, title)
    return finish(name, [Frame(mol, 0, None, None, "input")], [job], "Dalton input", fmt="dalton-mol")
