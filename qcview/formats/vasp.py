"""VASP files: POSCAR/CONTCAR, OUTCAR, XDATCAR, vasprun.xml and the "movie" trajectory
format (header ``... NCLASS=n ATOM=A B C``)."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET

from . import reader
from ._common import EV_TO_HARTREE, Frame, Job, Molecule, ffloat, finish, is_float, stem
from ..elements import is_element, normalize_symbol
from .cif import robust, PERIODIC_WARNING, cell_volume, frac_to_cart


def _species_token(tok):
    """'Fe_pv' / 'Fe/abc123' / 'O_s' -> element symbol, or None."""
    base = re.split(r"[_/.:]", tok.strip())[0]
    if not base or not base[0].isalpha():
        return None
    sym = normalize_symbol(base)
    return sym if is_element(sym) and sym.lower() == base.lower() else None


def _c(line):
    """Strip a trailing '#' or '!' comment from a header line."""
    return re.split(r"[#!]", line, maxsplit=1)[0]


def _floats(line, n=3):
    parts = line.split()
    if len(parts) < n:
        raise ValueError
    return [ffloat(p) for p in parts[:n]]


def _ints(line):
    parts = _c(line).split()
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return [int(p) for p in parts]


def _scale_factors(scale_line, vectors):
    """POSCAR scale line -> per-Cartesian-axis factors (sx, sy, sz). One value scales
    everything; a negative single value is the cell volume; three values scale x, y, z."""
    vals = [ffloat(v) for v in _c(scale_line).split()[:3] if is_float(v)]
    if not vals:
        raise ValueError("missing scale factor")
    if len(vals) == 3 and all(v > 0 for v in vals):
        return vals
    s = vals[0]
    if s < 0:
        vol = abs(cell_volume(vectors))
        if vol < 1e-12:
            raise ValueError("zero cell volume")
        s = (abs(s) / vol) ** (1.0 / 3.0)
    return [s, s, s]


def _scale(rows, f):
    return [[r[0] * f[0], r[1] * f[1], r[2] * f[2]] for r in rows]


def _expand(species, counts):
    out = []
    for s, c in zip(species, counts):
        out.extend([s] * c)
    return out


# ---------------------------------------------------------------- POSCAR / CONTCAR

def _looks_like_poscar(lines):
    try:
        if len(lines) < 8:
            return False
        scale = _c(lines[1]).split()
        if not scale or len(scale) > 3 or not all(is_float(v) for v in scale):
            return False
        for k in (2, 3, 4):
            _floats(_c(lines[k]))
        if _ints(lines[5]):
            return True
        return bool(_ints(lines[6])) and all(t[0].isalpha() for t in _c(lines[5]).split())
    except (ValueError, IndexError):
        return False


def _detect_poscar(head, name):
    base = os.path.basename(name).upper()
    lines = head.splitlines()[:12]
    ok = _looks_like_poscar(lines)
    if not ok:
        return 0
    if "POSCAR" in base or "CONTCAR" in base:
        return 60
    return 30


def _poscar_block(lines, i, species_hint=None, warnings=None, need_header=True):
    """Parse a POSCAR-like block starting at line i. Returns (Molecule, next index)."""
    comment = lines[i]
    raw = [_floats(_c(lines[i + k])) for k in (2, 3, 4)]
    factors = _scale_factors(lines[i + 1], raw)
    cell = _scale(raw, factors)
    j = i + 5
    species = None
    if not _ints(lines[j]):
        species = [_species_token(t) for t in _c(lines[j]).split()]
        if not all(species):
            raise ValueError(f"line {j + 1}: cannot read element names {lines[j].strip()!r}")
        j += 1
    counts = _ints(lines[j])
    if not counts:
        raise ValueError(f"line {j + 1}: expected the number of atoms per species")
    j += 1
    if species is None:
        species = species_hint
    if species is None:
        guess = [_species_token(t) for t in comment.split()[:len(counts)]]
        if len(guess) == len(counts) and all(guess):
            species = guess
            if warnings is not None:
                warnings.append("VASP 4 file without an element line: element names taken from "
                                "the title line.")
    if lines[j].strip()[:1] in ("S", "s"):
        j += 1  # selective dynamics
    mode = lines[j].strip()[:1].lower()
    cartesian = mode in ("c", "k")
    j += 1
    natoms = sum(counts)
    rows = lines[j:j + natoms]
    if len(rows) < natoms:
        raise ValueError("file ends before all atomic positions were read")
    coords, labels = [], []
    for k, row in enumerate(rows):
        parts = row.split()
        try:
            xyz = [ffloat(p) for p in parts[:3]]
        except (ValueError, IndexError):
            raise ValueError(f"line {j + k + 1}: bad atomic position") from None
        coords.append(xyz)
        extra = [p for p in parts[3:] if p not in ("T", "F", "!", "#")]
        labels.append(_species_token(extra[-1].lstrip("!#")) if extra else None)
    if species is None:
        if all(labels):
            species_list = labels
        else:
            raise ValueError("VASP 4 POSCAR without element names: the elements are only listed "
                             "in the POTCAR. Add a line with the element symbols (VASP 5 format) "
                             "above the atom counts.")
    else:
        if len(species) != len(counts):
            raise ValueError("number of element names and atom counts differ")
        species_list = _expand(species, counts)
    if cartesian:
        coords = _scale(coords, factors)
    else:
        coords = [frac_to_cart(f, cell) for f in coords]
    return Molecule(species_list, coords, cell=cell), j + natoms


@reader("vasp-poscar", "VASP POSCAR/CONTCAR", (".vasp", ".poscar", ".contcar"), _detect_poscar)
@robust
def parse_poscar(text, name="POSCAR"):
    lines = text.splitlines() + [""] * 3
    warnings = [PERIODIC_WARNING]
    try:
        mol, _ = _poscar_block(lines, 0, warnings=warnings)
    except IndexError:
        raise ValueError("POSCAR file is truncated") from None
    title = lines[0].strip()
    job = Job(stem(name) or name, program="vasp", title=title or None)
    frame = Frame(mol, 0, None, None, "geometry", title)
    return finish(name, [frame], [job], "VASP", warnings, "vasp-poscar")


# ---------------------------------------------------------------- XDATCAR

def _detect_xdatcar(head, name):
    score = 0
    if re.search(r"^\s*(Direct|Cartesian) configuration=", head, re.M | re.I):
        score = 60
    elif "XDATCAR" in os.path.basename(name).upper() and "Konfig=" in head:
        score = 50
    return score


@reader("vasp-xdatcar", "VASP XDATCAR trajectory", (), _detect_xdatcar)
@robust
def parse_xdatcar(text, name="XDATCAR"):
    lines = text.splitlines()
    n = len(lines)
    warnings = [PERIODIC_WARNING]
    frames = []
    cell = species = None
    i = 0
    title = lines[0].strip() if lines else ""
    while i < n:
        line = lines[i]
        low = line.strip().lower()
        if not low:
            i += 1
            continue
        if "configuration" in low or low.startswith("konfig"):
            if cell is None or species is None:
                raise ValueError("XDATCAR configuration before the lattice header")
            cartesian = low.startswith("cart")
            natoms = len(species)
            rows = lines[i + 1:i + 1 + natoms]
            if len(rows) < natoms:
                warnings.append("Last configuration is incomplete and was skipped.")
                break
            try:
                coords = [_floats(r) for r in rows]
            except ValueError:
                raise ValueError(f"line {i + 2}: bad coordinates in XDATCAR") from None
            if cartesian:
                coords = _scale(coords, factors)
            else:
                coords = [frac_to_cart(f, cell) for f in coords]
            m = re.search(r"(\d+)", low)
            step = int(m.group(1)) if m else len(frames) + 1
            frames.append(Frame(Molecule(list(species), coords, cell=[r[:] for r in cell]), 0,
                                step, None, "md"))
            i += 1 + natoms
            continue
        # a (possibly repeated, for variable-cell runs) header block
        try:
            vecs = [_floats(lines[i + k]) for k in (2, 3, 4)]
            factors = _scale_factors(lines[i + 1], vecs)
            cell = _scale(vecs, factors)
            j = i + 5
            names = None
            if not _ints(lines[j]):
                names = [_species_token(t) for t in lines[j].split()]
                j += 1
            counts = _ints(lines[j])
            if not counts:
                raise ValueError
            if names is None or not all(names):
                guess = [_species_token(t) for t in lines[i].split()[:len(counts)]]
                if not all(guess) or len(guess) != len(counts):
                    raise ValueError("XDATCAR without element names (VASP 4 format) is not supported")
                names = guess
            species = _expand(names, counts)
            i = j + 1
        except (ValueError, IndexError) as exc:
            if frames:
                warnings.append(f"Stopped reading at line {i + 1}: unrecognised content.")
                break
            raise ValueError(str(exc) or f"line {i + 1}: unrecognised XDATCAR header") from None
    if not frames:
        raise ValueError("no configurations found in XDATCAR")
    job = Job(stem(name), program="vasp", title=title or None)
    return finish(name, frames, [job], "VASP", warnings, "vasp-xdatcar")


# ---------------------------------------------------------------- OUTCAR

_TOTEN = re.compile(r"free  energy\s+TOTEN\s*=\s*(-?\d+\.\d+)")
_IBRION = re.compile(r"IBRION\s*=\s*(-?\d+)")
_VERSION = re.compile(r"^\s*vasp\.(\S+)")


def _detect_outcar(head, name):
    first = head.lstrip()[:200]
    if re.match(r"vasp\.\d", first) and ("POTCAR:" in head or "INCAR:" in head):
        return 100
    if "OUTCAR" in os.path.basename(name).upper() and "TOTEN" in head:
        return 60
    return 0


@reader("vasp-outcar", "VASP OUTCAR", (), _detect_outcar)
@robust
def parse_outcar(text, name="OUTCAR"):
    lines = text.splitlines()
    n = len(lines)
    warnings = [PERIODIC_WARNING]
    species, potcar, counts = [], [], None
    cell = None
    ibrion = None
    version = ""
    energy = None
    frames = []
    converged = False
    i = 0
    while i < n:
        line = lines[i]
        if not version:
            m = _VERSION.match(line)
            if m:
                version = m.group(1)
        if "VRHFIN" in line:
            m = re.search(r"VRHFIN\s*=\s*([A-Za-z]+)", line)
            if m:
                species.append(normalize_symbol(m.group(1)))
        elif line.startswith(" POTCAR:"):
            parts = line.split()
            if len(parts) >= 3:
                potcar.append(_species_token(parts[2]))
        elif "ions per type" in line:
            counts = [int(v) for v in line.split("=")[1].split()]
        elif ibrion is None and "IBRION" in line:
            m = _IBRION.search(line)
            if m:
                ibrion = int(m.group(1))
        elif "direct lattice vectors" in line:
            try:
                cell = [_floats(lines[i + k]) for k in (1, 2, 3)]
            except (ValueError, IndexError):
                pass
            i += 4
            continue
        elif "free  energy" in line:
            m = _TOTEN.search(line)
            if m:
                energy = float(m.group(1)) * EV_TO_HARTREE
        elif "reached required accuracy" in line:
            converged = True
        elif line.startswith(" POSITION") and "TOTAL-FORCE" in line:
            if counts is None:
                raise ValueError("OUTCAR: 'ions per type' not found before the first geometry")
            natoms = sum(counts)
            names = species if len(species) == len(counts) else None
            if names is None:
                uniq = []
                for p in potcar:
                    if p and (not uniq or len(uniq) < len(counts)):
                        uniq.append(p)
                names = uniq[:len(counts)] if len(uniq) >= len(counts) else None
            if names is None:
                raise ValueError("OUTCAR: element names (VRHFIN/POTCAR lines) not found")
            rows = lines[i + 2:i + 2 + natoms]
            if len(rows) < natoms:
                warnings.append("Last geometry is incomplete and was skipped.")
                break
            try:
                coords = [_floats(r) for r in rows]
            except ValueError:
                warnings.append(f"line {i + 3}: unreadable positions; stopped reading.")
                break
            frames.append(Frame(Molecule(_expand(names, counts), coords,
                                         cell=[r[:] for r in cell] if cell else None),
                                0, len(frames) + 1, energy, "opt-cycle"))
            energy = None
            i += 2 + natoms
            continue
        i += 1
    if ibrion == 0:
        kind = "md"
    elif ibrion in (5, 6, 7, 8):
        kind = "frame"
        warnings.append("Finite-difference run (IBRION=%d): frames are the displaced geometries; "
                        "the first one is the reference structure." % ibrion)
    elif ibrion in (1, 2, 3):
        kind = "opt-cycle"
    else:
        kind = "frame"
    for f in frames:
        f.kind = kind
    if converged and kind == "opt-cycle" and frames:
        frames[-1].kind = "final"
    if len(frames) == 1 and kind != "md":
        frames[0].kind, frames[0].cycle = "geometry", None
    job = Job(stem(name), program="vasp", converged=converged)
    return finish(name, frames, [job], f"VASP {version}".strip(), warnings, "vasp-outcar")


# ---------------------------------------------------------------- vasprun.xml

def _detect_vasprun(head, name):
    if "<modeling>" in head and re.search(r'name="program"[^>]*>\s*vasp', head):
        return 100
    return 0


def _xml_structure(node, species):
    basis = node.find("crystal/varray[@name='basis']")
    pos = node.find("varray[@name='positions']")
    if basis is None or pos is None:
        return None
    cell = [[ffloat(x) for x in v.text.split()] for v in basis.findall("v")]
    fracs = [[ffloat(x) for x in v.text.split()] for v in pos.findall("v")]
    if len(fracs) != len(species):
        return None
    return Molecule(list(species), [frac_to_cart(f, cell) for f in fracs], cell=cell)


@reader("vasp-xml", "VASP vasprun.xml", (".xml",), _detect_vasprun)
@robust
def parse_vasprun(text, name="vasprun.xml"):
    warnings = [PERIODIC_WARNING]
    text = re.sub(r"^<\?xml[^>]*\?>", "", text.lstrip())
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        cut = text.rfind("</calculation>")
        if cut < 0:
            raise ValueError("vasprun.xml is truncated before the first ionic step") from None
        try:
            root = ET.fromstring(text[:cut + len("</calculation>")] + "\n</modeling>")
        except ET.ParseError as exc:
            raise ValueError(f"vasprun.xml is not well-formed: {exc}") from None
        warnings.append("vasprun.xml is incomplete (run still going or crashed); "
                        "read the finished ionic steps.")
    species = []
    for rc in root.findall("atominfo/array[@name='atoms']/set/rc"):
        cs = rc.findall("c")
        if cs:
            species.append(normalize_symbol(cs[0].text.strip()))
    if not species:
        raise ValueError("vasprun.xml: no <atominfo> element list")
    version = ""
    for i in root.findall("generator/i"):
        if i.get("name") == "version":
            version = (i.text or "").strip()
    ibrion = None
    for i in root.findall("incar/i"):
        if i.get("name") == "IBRION":
            try:
                ibrion = int(i.text.strip())
            except (TypeError, ValueError):
                pass
    kind = "md" if ibrion == 0 else "opt-cycle" if ibrion in (1, 2, 3, None) else "frame"
    frames = []
    for calc in root.findall("calculation"):
        node = calc.find("structure")
        if node is None:
            continue
        mol = _xml_structure(node, species)
        if mol is None:
            continue
        energy = None
        for e in calc.findall("energy/i"):
            if e.get("name") == "e_fr_energy":
                energy = ffloat(e.text) * EV_TO_HARTREE
        frames.append(Frame(mol, 0, len(frames) + 1, energy, kind))
    if not frames:
        for tag in ("finalpos", "initialpos"):
            node = root.find(f"structure[@name='{tag}']")
            if node is not None:
                mol = _xml_structure(node, species)
                if mol is not None:
                    frames.append(Frame(mol, 0, None, None, "geometry"))
                    break
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    job = Job(stem(name), program="vasp")
    return finish(name, frames, [job], f"VASP {version}".strip(), warnings, "vasp-xml")


# ---------------------------------------------------------------- movie ("NCLASS=... ATOM=...")

def _detect_movie(head, name):
    first = head.split("\n", 1)[0]
    return 60 if "NCLASS=" in first and "ATOM=" in first else 0


@reader("vasp-movie", "VASP movie trajectory", (".vasp",), _detect_movie)
@robust
def parse_movie(text, name="movie.vasp"):
    lines = text.splitlines()
    if len(lines) < 3:
        raise ValueError("movie file is too short")
    m = re.search(r"ATOM=\s*(.+)$", lines[0])
    names = [_species_token(t) for t in m.group(1).split()] if m else []
    counts = _ints(lines[1]) if len(lines) > 1 else None
    if not names or not all(names) or not counts or len(counts) != len(names):
        raise ValueError("movie file: cannot read the ATOM= element list and counts")
    cartesian = lines[2].strip()[:1].lower() in ("c", "k")
    species = _expand(names, counts)
    natoms = len(species)
    warnings = [PERIODIC_WARNING]
    frames = []
    i, n = 3, len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        try:
            scale = ffloat(lines[i].split()[0])
            vecs = []
            j = i + 1
            while len(vecs) < 3:
                if lines[j].strip():
                    vecs.append(_floats(lines[j]))
                j += 1
            cell = [[x * scale for x in v] for v in vecs]
            while not lines[j].strip():
                j += 1
            rows = lines[j:j + natoms]
            if len(rows) < natoms:
                warnings.append("Last frame is incomplete and was skipped.")
                break
            coords = [_floats(r) for r in rows]
        except (ValueError, IndexError):
            if frames:
                warnings.append(f"Stopped reading at line {i + 1}: unrecognised content.")
                break
            raise ValueError(f"line {i + 1}: unrecognised movie frame") from None
        if cartesian:
            coords = [[x * scale for x in c] for c in coords]
        else:
            coords = [frac_to_cart(f, cell) for f in coords]
        frames.append(Frame(Molecule(list(species), coords, cell=cell), 0, len(frames) + 1, None,
                            "frame"))
        i = j + natoms
    return finish(name, frames, [Job(stem(name), program="vasp")], "VASP", warnings, "vasp-movie")
