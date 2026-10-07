"""Smaller structure formats: GROMACS .gro, HyperChem .hin, Tinker .xyz/.tnk/.arc,
SHELX .ins/.res, and headerless Cartesian coordinate lists ("Z x y z" lines)."""

from __future__ import annotations

import re

from . import reader
from ._common import Frame, Job, Molecule, ffloat, finish, is_float, stem, symbol
from ..elements import SYMBOLS, is_element, normalize_symbol
from .cif import (robust, PERIODIC_WARNING, IDENTITY, cell_from_parameters, expand_symmetry, frac_to_cart,
                  parse_symop)

_ORGANIC = set("CHNOSPFBI")


def _exact(tok):
    """Element if ``tok`` is exactly an element symbol (any case), else None."""
    s = normalize_symbol(tok)
    return s if is_element(s) and s.lower() == tok.lower() else None


def _name_element(name, residue=""):
    """Element from a force-field atom name (GROMACS / Tinker heuristics).

    - single-atom ions whose residue equals the atom name (NA/NA, CL/CL, ZN, MG...) -> that ion
    - mixed-case names keep a two-letter element (Cl1, Na+, Fe)
    - CL / BR prefixes -> chlorine / bromine
    - otherwise the first letter when it is an organic element (CA = alpha carbon, HO = hydroxyl H)
    - otherwise a leading two-letter element (FE, ZN, MG, ...)
    """
    raw = name.strip()
    core = raw.lstrip("0123456789")
    letters = re.match(r"[A-Za-z]*", core).group(0)
    if not letters:
        return "X"
    res = residue.strip().upper().rstrip("+-0123456789")
    up = letters.upper()
    if res and res == up and _exact(up[:2]) and len(up) <= 2:
        return _exact(up[:2])
    if len(letters) >= 2 and letters[0].isupper() and letters[1].islower() and _exact(letters[:2]):
        return _exact(letters[:2])
    if up[:2] in ("CL", "BR"):
        return "Cl" if up[:2] == "CL" else "Br"
    if up[0] in _ORGANIC:
        return up[0]
    if len(up) >= 2 and _exact(up[:2]):
        return _exact(up[:2])
    if up in ("MW", "LP", "EP", "M", "DUM", "VS"):
        return "X"
    s = _exact(up[0])
    return s or "X"


# ---------------------------------------------------------------- GROMACS .gro

def _detect_gro(head, name):
    lines = head.splitlines()
    if len(lines) < 4:
        return 0
    try:
        n = int(lines[1].strip())
    except ValueError:
        return 0
    if n <= 0:
        return 0
    atom = lines[2]
    if len(atom) < 44 or not atom[0:5].strip().isdigit() or not is_float(atom[20:28]):
        return 0
    return 50 if name.lower().endswith(".gro") else 40


def _gro_coords(line):
    """Positions (nm) from a .gro atom line; field width follows the decimal precision."""
    rest = line[20:]
    p1 = rest.find(".")
    p2 = rest.find(".", p1 + 1)
    if p1 >= 0 and p2 > p1:
        w = p2 - p1
        try:
            return [float(rest[k * w:(k + 1) * w]) for k in range(3)]
        except ValueError:
            pass
    return [float(v) for v in rest.split()[:3]]


@reader("gro", "GROMACS structure (.gro)", (".gro",), _detect_gro)
@robust
def parse_gro(text, name="conf.gro"):
    lines = text.splitlines()
    frames, warnings = [], []
    i, n = 0, len(lines)
    while i + 1 < n:
        if not lines[i].strip() and not lines[i + 1].strip():
            break
        title = lines[i].strip()
        try:
            count = int(lines[i + 1].strip())
        except ValueError:
            if frames:
                warnings.append(f"Stopped at line {i + 2}: expected an atom count.")
                break
            raise ValueError("line 2 of a .gro file must be the number of atoms") from None
        block = lines[i + 2:i + 2 + count]
        if len(block) < count or i + 2 + count >= n:
            if frames:
                warnings.append("Last frame is truncated and was skipped.")
                break
            raise ValueError("the .gro file ends before all atoms (and the box line) were read")
        syms, coords = [], []
        for k, line in enumerate(block):
            try:
                xyz = _gro_coords(line)
            except (ValueError, IndexError):
                raise ValueError(f"line {i + 3 + k}: bad .gro atom line") from None
            syms.append(_name_element(line[10:15], line[5:10]))
            coords.append([10.0 * v for v in xyz])
        box = [float(v) * 10.0 for v in lines[i + 2 + count].split()]
        cell = None
        if len(box) >= 3 and any(box[:3]):
            if len(box) >= 9:
                cell = [[box[0], box[3], box[4]], [box[5], box[1], box[6]], [box[7], box[8], box[2]]]
            else:
                cell = [[box[0], 0.0, 0.0], [0.0, box[1], 0.0], [0.0, 0.0, box[2]]]
        m = re.search(r"t=\s*(\S+)", title)
        note = f"t = {m.group(1)} ps" if m else title
        frames.append(Frame(Molecule(syms, coords, cell=cell), 0, len(frames) + 1, None, "md", note))
        i += 3 + count
    if not frames:
        raise ValueError("no frames found in .gro file")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    if any(f.molecule.cell for f in frames):
        warnings.insert(0, PERIODIC_WARNING)
    warnings.append("Elements were guessed from GROMACS atom/residue names (first letter, CL/BR, "
                    "and single-atom ions such as NA/NA); unusual names may be wrong or shown as X.")
    job = Job(stem(name), program="gromacs", title=frames[0].note or None)
    return finish(name, frames, [job], "GROMACS", warnings, "gro")


# ---------------------------------------------------------------- HyperChem .hin

def _detect_hin(head, name):
    if re.search(r"^\s*atom\s+\d+\s+\S+\s+[A-Za-z]{1,2}\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+", head,
                 re.M) and re.search(r"^\s*(mol|endmol)\b", head, re.M):
        return 60
    return 0


@reader("hin", "HyperChem (.hin)", (".hin",), _detect_hin)
@robust
def parse_hin(text, name="molecule.hin"):
    syms, coords, bonds_raw = [], [], []
    index = {}
    mol_no = 0
    frames = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith(";"):
            continue
        key = parts[0].lower()
        if key == "mol":
            mol_no += 1
        elif key == "atom" and len(parts) >= 11:
            try:
                n = int(parts[1])
                xyz = [ffloat(p) for p in parts[7:10]]
                nb = int(parts[10])
            except ValueError:
                raise ValueError(f"bad HyperChem atom line: {line.strip()!r}") from None
            index[(mol_no, n)] = len(syms)
            sym = _exact(parts[3]) or ("H" if parts[3] in ("D", "T") else "X")
            syms.append(sym)
            coords.append(xyz)
            for k in range(nb):
                try:
                    bonds_raw.append((mol_no, n, int(parts[11 + 2 * k])))
                except (IndexError, ValueError):
                    break
    if not syms:
        raise ValueError("no 'atom' records found in .hin file")
    bonds = set()
    for mol, a, b in bonds_raw:
        i, j = index.get((mol, a)), index.get((mol, b))
        if i is not None and j is not None and i != j:
            bonds.add((min(i, j), max(i, j)))
    frames.append(Frame(Molecule(syms, coords, forced_bonds=bonds), 0, None, None, "geometry"))
    job = Job(stem(name), program="hyperchem")
    return finish(name, frames, [job], "HyperChem", [], "hin")


# ---------------------------------------------------------------- Tinker .xyz / .tnk / .arc

def _tinker_atom(parts):
    """True if a split line looks like 'index name x y z type [bonds...]'."""
    if len(parts) < 6 or not parts[0].isdigit() or not parts[1][:1].isalpha():
        return False
    if not all(is_float(p) for p in parts[2:5]):
        return False
    return all(p.lstrip("-").isdigit() for p in parts[5:])


def _detect_tinker(head, name):
    lines = head.splitlines()
    if len(lines) < 2:
        return 0
    first = lines[0].split()
    if not first or not first[0].isdigit():
        return 0
    k = 1
    if len(lines) > 1 and len(lines[1].split()) == 6 and all(is_float(p) for p in lines[1].split()):
        k = 2  # periodic box line
    rows = [ln.split() for ln in lines[k:k + 3] if ln.strip()]
    if rows and all(_tinker_atom(r) for r in rows) and rows[0][0] == "1":
        return 60 if name.lower().endswith((".tnk", ".txyz", ".arc")) else 45
    return 0


@reader("tinker", "Tinker XYZ (.txyz/.tnk/.arc)", (".tnk", ".txyz", ".arc", ".xyz"), _detect_tinker)
@robust
def parse_tinker(text, name="molecule.txyz"):
    lines = text.splitlines()
    frames, warnings = [], []
    i, n = 0, len(lines)
    title = ""
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        head = lines[i].split()
        try:
            count = int(head[0])
        except (ValueError, IndexError):
            if frames:
                break
            raise ValueError("Tinker file must start with the number of atoms") from None
        if not frames:
            title = " ".join(head[1:])
        i += 1
        cell = None
        if i < n and len(lines[i].split()) == 6 and all(is_float(p) for p in lines[i].split()):
            p = [ffloat(v) for v in lines[i].split()]
            cell = cell_from_parameters(*p)
            i += 1
        block = lines[i:i + count]
        if len(block) < count:
            if frames:
                warnings.append("Last frame is truncated and was skipped.")
                break
            block = [b for b in block if b.strip()]
            if not block or not all(_tinker_atom(b.split()) for b in block):
                raise ValueError("Tinker file ends before all atoms were read")
            warnings.append(f"The header announces {count} atoms but the file lists {len(block)}.")
            count = len(block)
        syms, coords, index, links = [], [], {}, []
        for k, line in enumerate(block):
            parts = line.split()
            if len(parts) < 5 or not parts[0].isdigit():
                raise ValueError(f"line {i + k + 1}: bad Tinker atom line")
            index[int(parts[0])] = k
            syms.append(_name_element(parts[1]))
            coords.append([ffloat(v) for v in parts[2:5]])
            links.append([int(v) for v in parts[6:] if v.lstrip("-").isdigit()])
        bonds = set()
        for k, nbrs in enumerate(links):
            for b in nbrs:
                j = index.get(b)
                if j is not None and j != k:
                    bonds.add((min(j, k), max(j, k)))
        frames.append(Frame(Molecule(syms, coords, forced_bonds=bonds, cell=cell), 0,
                            len(frames) + 1, None, "frame"))
        i += count
    if not frames:
        raise ValueError("no atoms found in Tinker file")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    if any(f.molecule.cell for f in frames):
        warnings.insert(0, PERIODIC_WARNING)
    warnings.append("Elements were derived from the Tinker atom names (the force-field parameter "
                    "file is not read).")
    job = Job(stem(name), program="tinker", title=title or None)
    return finish(name, frames, [job], "Tinker", warnings, "tinker")


# ---------------------------------------------------------------- SHELX .ins / .res

_SHELX_CMDS = set("""
TITL CELL ZERR LATT SYMM SFAC DISP UNIT LAUE REM MORE TIME END HKLF OMIT SHEL BASF TWIN EXTI
SWAT HOPE MERG SPEC RESI MOVE ANIS AFIX HFIX FRAG FEND EXYZ EADP EQIV CONN PART BIND FREE DFIX
DANG BUMP SAME SADI CHIV FLAT DELU SIMU DEFS ISOR NCSY SUMP L.S. CGLS BLOC DAMP STIR WGHT FVAR
BOND CONF MPLA RTAB HTAB LIST ACTA SIZE TEMP WPDB FMAP GRID PLAN MOLE NEUT ABIN ANSC ANSR TWST
XNPD RIGU PRIG WIGL LONE SHEL STIR WIGL FLAP SPIN HTAB DFIX
""".split())

_LATT_TRANSLATIONS = {
    1: [],
    2: [(0.5, 0.5, 0.5)],
    3: [(2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)],
    4: [(0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)],
    5: [(0, 0.5, 0.5)],
    6: [(0.5, 0, 0.5)],
    7: [(0.5, 0.5, 0)],
}


def _detect_shelx(head, name):
    has_cell = re.search(r"^CELL\s+\S+\s+\S+\s+\S+\s+\S+", head, re.M)
    has_sfac = re.search(r"^SFAC\s+\S+", head, re.M)
    if has_cell and has_sfac:
        return 60 if re.search(r"^(TITL|LATT|UNIT|FVAR|HKLF)\b", head, re.M) else 40
    return 0


def _shelx_coord(v):
    """Remove the SHELX fixed-parameter offset (10.25 -> 0.25)."""
    if abs(v) >= 5.0:
        return v - 10.0 * round(v / 10.0) if abs(v) < 15.0 else v % 1.0
    return v


@reader("shelx", "SHELX instruction/result file (.ins/.res)", (".ins", ".res"), _detect_shelx)
@robust
def parse_shelx(text, name="structure.ins"):
    raw = text.splitlines()
    lines = []
    for line in raw:  # join '=' continuation lines
        if lines and lines[-1].rstrip().endswith("=") and not lines[-1].upper().startswith("REM"):
            lines[-1] = lines[-1].rstrip()[:-1] + " " + line.strip()
        else:
            lines.append(line)
    cell_params = None
    latt = 1
    symm = []
    sfac = []
    title = None
    atoms = []
    warnings = []
    for line in lines:
        s = line.split("!")[0].strip()
        if not s:
            continue
        parts = s.split()
        cmd = parts[0].upper()
        if cmd == "TITL":
            title = s[4:].strip() or None
        elif cmd == "CELL" and len(parts) >= 8:
            cell_params = [ffloat(v) for v in parts[2:8]]
        elif cmd == "LATT" and len(parts) >= 2:
            latt = int(parts[1])
        elif cmd == "SYMM":
            symm.append(s[4:].strip())
        elif cmd == "SFAC":
            rest = parts[1:]
            if len(rest) >= 2 and all(is_float(v) for v in rest[1:]):
                sfac.append(rest[0])  # long form: one element with explicit coefficients
            else:
                sfac.extend(v for v in rest if not is_float(v))
        elif cmd in ("HKLF", "END"):
            break
        elif cmd in _SHELX_CMDS or cmd[:4] in _SHELX_CMDS:
            continue
        elif len(parts) >= 5 and parts[1].isdigit() and all(is_float(v) for v in parts[2:5]):
            if re.match(r"^Q\d+$", cmd):
                continue  # difference-map peaks
            atoms.append((parts[0], int(parts[1]), [ffloat(v) for v in parts[2:5]]))
    if cell_params is None:
        raise ValueError("SHELX file without a CELL instruction")
    if not atoms:
        raise ValueError("no atoms found in SHELX file")
    cell = cell_from_parameters(*cell_params)
    syms, fracs = [], []
    for label, sf, xyz in atoms:
        el = sfac[sf - 1] if 1 <= sf <= len(sfac) else label
        s = _exact(el) or symbol(label)
        syms.append(s if is_element(s) else "X")
        fracs.append([_shelx_coord(v) for v in xyz])
    ops = [IDENTITY]
    try:
        ops += [parse_symop(op) for op in symm]
    except (ValueError, ZeroDivisionError):
        warnings.append("Unreadable SYMM card; showing the asymmetric unit only.")
        ops = [IDENTITY]
    if latt > 0:  # centrosymmetric: add the inversion images
        ops = ops + [([[-x for x in row] for row in rot], [-t for t in tr]) for rot, tr in ops]
    centring = _LATT_TRANSLATIONS.get(abs(latt))
    if centring is None:
        warnings.append(f"Unknown LATT {latt}; lattice centring not applied.")
        centring = []
    ops = ops + [(rot, [tr[k] + c[k] for k in range(3)]) for c in centring for rot, tr in ops]
    syms, fracs, _ = expand_symmetry(syms, fracs, ops, cell)
    mol = Molecule(syms, [frac_to_cart(f, cell) for f in fracs], cell=cell)
    warnings.insert(0, PERIODIC_WARNING)
    job = Job(stem(name), program="shelx", title=title)
    frame = Frame(mol, 0, None, None, "geometry")
    return finish(name, [frame], [job], "SHELX", warnings, "shelx")


# ---------------------------------------------------------------- headerless coordinates

def _coord_row(line):
    parts = line.split()
    if len(parts) != 4:
        return None
    if not all(is_float(p) for p in parts[1:]):
        return None
    tok = parts[0]
    if tok.isdigit():
        z = int(tok)
        return SYMBOLS[z] if 0 < z < len(SYMBOLS) else None
    s = _exact(re.sub(r"\d+$", "", tok)) if tok[:1].isalpha() else None
    return s


def _detect_coords(head, name):
    lines = [ln for ln in head.splitlines()[:40]]
    rows = [ln for ln in lines if ln.strip()]
    if not rows or rows[0].lstrip()[:1] in ("*", "!", "%", "$", "#", "&", "@", "["):
        return 0
    start = 1 if _coord_row(rows[0]) is None else 0
    sample = rows[start:start + 10]
    if len(sample) >= 2 and all(_coord_row(r) for r in sample):
        return 15
    return 0


@reader("coords", "Plain Cartesian coordinates (Z/symbol x y z)", (".xyz", ".trj", ".txt", ".crd"),
        _detect_coords)
@robust
def parse_coords(text, name="coords.xyz"):
    """Lines of 'Z x y z' or 'Sym x y z' in Angstrom; blank lines or title lines separate frames."""
    frames, syms, coords = [], [], []
    title = ""

    def flush():
        nonlocal syms, coords, title
        if syms:
            frames.append(Frame(Molecule(syms, coords), 0, len(frames) + 1, None, "frame", title))
        syms, coords, title = [], [], ""

    for k, line in enumerate(text.splitlines()):
        if not line.strip():
            flush()
            continue
        s = _coord_row(line)
        if s is None:
            flush()
            title = line.strip()[:80]  # e.g. "Structure 2": label of the next frame
            continue
        parts = line.split()
        syms.append(s)
        coords.append([ffloat(p) for p in parts[1:4]])
    flush()
    if not frames:
        raise ValueError("no coordinate lines found")
    counts = {len(f.molecule) for f in frames}
    warnings = []
    if len(frames) > 1 and len(counts) > 1:
        warnings.append("Frames have different numbers of atoms.")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    return finish(name, frames, [Job(stem(name), program="coords")], "Cartesian coordinates",
                  warnings, "coords")
