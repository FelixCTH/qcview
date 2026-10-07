"""Crystallographic Information Files (.cif) plus lattice/symmetry helpers shared by the
periodic-structure readers (VASP, Quantum ESPRESSO, CRYSTAL, PDB, SHELX, GROMACS)."""

from __future__ import annotations

import functools
import math
import re

from . import reader
from ._common import Frame, Job, Molecule, finish, stem, symbol

PERIODIC_WARNING = ("Periodic structure: showing one unit cell; bonds across cell boundaries "
                    "are not drawn.")



def robust(fn):
    """Turn unexpected low-level errors from malformed input into ValueError, so that
    ``formats.load`` can fall back to the next candidate reader."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (IndexError, KeyError, ZeroDivisionError, TypeError, AttributeError,
                OverflowError) as exc:
            raise ValueError(f"malformed file ({type(exc).__name__}: {exc})") from exc
    return wrapper


# ---------------------------------------------------------------- lattice helpers


def cell_from_parameters(a, b, c, alpha=90.0, beta=90.0, gamma=90.0):
    """Lattice vectors (rows, same unit as a, b, c) in the standard orientation:
    a along x, b in the xy plane (the PDB/CIF/CRYSTAL convention)."""
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    if abs(sg) < 1e-8:
        raise ValueError("invalid cell: gamma is 0 or 180 degrees")
    cx = cb
    cy = (ca - cb * cg) / sg
    cz2 = 1.0 - cx * cx - cy * cy
    if cz2 <= 0:
        raise ValueError("invalid cell angles")
    return [[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [c * cx, c * cy, c * math.sqrt(cz2)]]


def cell_parameters(cell):
    """(a, b, c, alpha, beta, gamma) of a lattice given as three row vectors."""
    lengths = [math.sqrt(sum(x * x for x in v)) for v in cell]

    def ang(u, v, lu, lv):
        return math.degrees(math.acos(max(-1.0, min(1.0, sum(p * q for p, q in zip(u, v)) / (lu * lv)))))
    a, b, c = lengths
    return (a, b, c, ang(cell[1], cell[2], b, c), ang(cell[0], cell[2], a, c), ang(cell[0], cell[1], a, b))


def frac_to_cart(f, cell):
    return [f[0] * cell[0][k] + f[1] * cell[1][k] + f[2] * cell[2][k] for k in range(3)]


def _inverse(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("singular lattice (zero cell volume)")
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def cart_to_frac(r, cell):
    inv = _inverse(cell)  # r = f . cell  ->  f = r . inv(cell)
    return [r[0] * inv[0][k] + r[1] * inv[1][k] + r[2] * inv[2][k] for k in range(3)]


def cell_volume(cell):
    (a, b, c), (d, e, f), (g, h, i) = cell
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


# ---------------------------------------------------------------- symmetry helpers

_TERM = re.compile(r"[+-]?[^+-]+")


def parse_symop(text):
    """'1/2-x, y+1/2, -z' -> (rotation rows, translation). Accepts x/y/z in any case,
    fractions or decimals, and implicit '+'. Raises ValueError on garbage."""
    parts = text.strip().strip("'\"").lower().replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"bad symmetry operation {text!r}")
    rot, trans = [], []
    for comp in parts:
        row, t = [0.0, 0.0, 0.0], 0.0
        if not comp:
            raise ValueError(f"bad symmetry operation {text!r}")
        for term in _TERM.findall(comp):
            sign = -1.0 if term[0] == "-" else 1.0
            body = term.lstrip("+-").rstrip("*")
            if body and body[-1] in "xyz":
                coef = body[:-1].rstrip("*")
                row["xyz".index(body[-1])] += sign * (_number(coef) if coef else 1.0)
            else:
                t += sign * _number(body)
        rot.append(row)
        trans.append(t)
    return rot, trans


def _number(s):
    if "/" in s:
        p, q = s.split("/", 1)
        return float(p) / float(q)
    return float(s)


def apply_symop(op, f):
    rot, t = op
    return [rot[k][0] * f[0] + rot[k][1] * f[1] + rot[k][2] * f[2] + t[k] for k in range(3)]


IDENTITY = ([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], [0.0, 0.0, 0.0])


def expand_symmetry(symbols, fracs, ops, cell, tol=0.1):
    """Apply every operation to every atom, wrap into [0, 1) and drop images that coincide
    (same element, closer than ``tol`` Angstrom under periodic boundary conditions).
    Returns (symbols, fractional coordinates, origin index of each atom)."""
    lengths = [math.sqrt(sum(x * x for x in v)) for v in cell]
    bins = [max(1, min(200, int(L / max(tol, 0.5)))) for L in lengths]
    grid = {}
    out_s, out_f, origin = [], [], []

    def key(f):
        return tuple(int(f[k] * bins[k]) % bins[k] for k in range(3))

    for idx, (s, f0) in enumerate(zip(symbols, fracs)):
        for op in ops or [IDENTITY]:
            f = [x - math.floor(x) for x in apply_symop(op, f0)]
            f = [0.0 if x >= 1.0 - 1e-9 else x for x in f]
            k0 = key(f)
            duplicate = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nk = ((k0[0] + dx) % bins[0], (k0[1] + dy) % bins[1], (k0[2] + dz) % bins[2])
                        for j in grid.get(nk, ()):
                            if out_s[j] != s:
                                continue
                            d = [f[k] - out_f[j][k] for k in range(3)]
                            d = [x - round(x) for x in d]
                            r = frac_to_cart(d, cell)
                            if r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < tol * tol:
                                duplicate = True
                                break
                        if duplicate:
                            break
                    if duplicate:
                        break
                if duplicate:
                    break
            if duplicate:
                continue
            grid.setdefault(k0, []).append(len(out_s))
            out_s.append(s)
            out_f.append(f)
            origin.append(idx)
    return out_s, out_f, origin


# ---------------------------------------------------------------- CIF tokenizer / parser

def _tokens(text):
    """Yield (token, quoted) pairs; text fields (;...;) count as quoted."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.startswith(";"):
            buf = [line[1:]]
            i += 1
            while i < n and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            i += 1
            yield "\n".join(buf).strip(), True
            continue
        j, m = 0, len(line)
        while j < m:
            ch = line[j]
            if ch.isspace():
                j += 1
                continue
            if ch == "#":
                break
            if ch in "'\"":
                k = j + 1
                while k < m and not (line[k] == ch and (k + 1 == m or line[k + 1].isspace())):
                    k += 1
                yield line[j + 1:k], True
                j = k + 1
                continue
            k = j
            while k < m and not line[k].isspace():
                k += 1
            yield line[j:k], False
            j = k
        i += 1


def _norm_tag(tag):
    return tag.lower().replace(".", "_")


def parse_cif_blocks(text):
    """List of (block name, items dict, loops list[dict tag->column]) in file order."""
    blocks = []
    current = None

    def new_block(name):
        nonlocal current
        current = (name, {}, [])
        blocks.append(current)

    new_block("")  # values that appear before any data_ header
    toks = list(_tokens(text))
    i, n = 0, len(toks)
    while i < n:
        tok, quoted = toks[i]
        low = tok.lower()
        if not quoted and low.startswith("data_"):
            new_block(tok[5:])
            i += 1
        elif not quoted and low == "loop_":
            i += 1
            tags = []
            while i < n and not toks[i][1] and toks[i][0].startswith("_"):
                tags.append(_norm_tag(toks[i][0]))
                i += 1
            values = []
            while i < n:
                t, q = toks[i]
                if not q and (t.startswith("_") or t.lower() in ("loop_", "stop_", "global_")
                              or t.lower().startswith(("data_", "save_"))):
                    break
                values.append(t)
                i += 1
            if tags:
                cols = {t: values[k::len(tags)] for k, t in enumerate(tags)}
                current[2].append(cols)
        elif not quoted and tok.startswith("_"):
            if i + 1 < n:
                current[1][_norm_tag(tok)] = toks[i + 1][0]
            i += 2
        else:
            i += 1  # save_ frames, stray values
    return [b for b in blocks if b[1] or b[2]]


_NUM = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def cif_number(value):
    """'0.1234(5)' -> 0.1234; '?' and '.' -> None."""
    if value is None:
        return None
    m = _NUM.match(value.strip())
    return float(m.group(0)) if m else None


def _lookup(items, loops, tag):
    if tag in items:
        return [items[tag]]
    for loop in loops:
        if tag in loop:
            return loop[tag]
    return None


def _element(type_symbol, label):
    for tok in (type_symbol, label):
        if tok and tok not in ("?", "."):
            s = symbol(tok)
            if s == "X" and tok[:1] in "Dd" and not tok[1:2].isalpha():
                s = "H"  # deuterium
            if s != "X":
                return s
    return "X"


_SYMOP_TAGS = ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz",
               "_symmetry_equiv_pos_xyz")


def _structure(name, items, loops, warnings):
    """Molecule from one data block, or None when it has no atoms."""
    loop = None
    for lp in loops:
        if "_atom_site_fract_x" in lp or "_atom_site_cartn_x" in lp:
            loop = lp
            break
    if loop is None:
        return None
    fractional = "_atom_site_fract_x" in loop
    axes = ("_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z") if fractional else \
        ("_atom_site_cartn_x", "_atom_site_cartn_y", "_atom_site_cartn_z")
    if not all(a in loop for a in axes):
        raise ValueError(f"CIF block {name!r}: incomplete atom-site coordinate columns")
    count = min(len(loop[a]) for a in axes)
    def column(*tags):
        for t in tags:
            if t in loop:
                return (loop[t] + [""] * count)[:count]
        return [""] * count
    labels = column("_atom_site_label", "_atom_site_label_atom_id")
    types = column("_atom_site_type_symbol")
    calc = column("_atom_site_calc_flag")
    occ = column("_atom_site_occupancy")
    model = column("_atom_site_pdbx_pdb_model_num") if "_atom_site_pdbx_pdb_model_num" in loop else None

    params = [cif_number(items.get(t)) for t in ("_cell_length_a", "_cell_length_b", "_cell_length_c",
                                                 "_cell_angle_alpha", "_cell_angle_beta",
                                                 "_cell_angle_gamma")]
    cell = None
    if all(p is not None for p in params[:3]):
        angles = [p if p is not None else 90.0 for p in params[3:]]
        cell = cell_from_parameters(*params[:3], *angles)
    if fractional and cell is None:
        raise ValueError(f"CIF block {name!r} has fractional coordinates but no cell lengths")

    symbols, coords, partial = [], [], False
    first_model = model[0] if model else None
    for k in range(count):
        if (calc[k] or "").lower() == "dum":
            continue
        if model and model[k] != first_model:
            continue
        xyz = [cif_number(loop[a][k]) for a in axes]
        if any(v is None for v in xyz):
            continue
        o = cif_number(occ[k])
        if o is not None and o < 0.999:
            partial = True
        symbols.append(_element(types[k], labels[k]))
        coords.append(xyz)
    if not symbols:
        return None
    if partial:
        warnings.append(f"{name or 'CIF'}: some sites are partially occupied (disorder); "
                        "all alternative positions are shown.")
    if not fractional:
        return Molecule(symbols, coords, cell=cell)

    ops = []
    for tag in _SYMOP_TAGS:
        vals = _lookup(items, loops, tag)
        if vals:
            for v in vals:
                try:
                    ops.append(parse_symop(v))
                except (ValueError, ZeroDivisionError):
                    warnings.append(f"ignored unreadable symmetry operation {v!r}")
            break
    if not ops:
        sg = (items.get("_symmetry_space_group_name_h-m") or items.get("_space_group_name_h-m_alt")
              or "").replace(" ", "").upper()
        if sg not in ("", "P1"):
            warnings.append(f"{name or 'CIF'}: no symmetry operations listed for space group {sg}; "
                            "showing the asymmetric unit only.")
        ops = [IDENTITY]
    symbols, fracs, _ = expand_symmetry(symbols, coords, ops, cell)
    return Molecule(symbols, [frac_to_cart(f, cell) for f in fracs], cell=cell)


def _detect(head, name):
    if re.search(r"^\s*data_\S*", head, re.M) and re.search(r"^\s*_(atom_site|cell_length)", head, re.M):
        return 50
    return 20 if re.search(r"^\s*data_\S+", head, re.M) and "loop_" in head else 0


@reader("cif", "Crystallographic Information File", (".cif", ".mmcif"), _detect)
@robust
def parse_cif(text, name="structure.cif"):
    warnings = []
    frames = []
    for block_name, items, loops in parse_cif_blocks(text):
        mol = _structure(block_name, items, loops, warnings)
        if mol is not None:
            frames.append(Frame(mol, 0, len(frames) + 1, None, "frame", f"data_{block_name}"))
    if not frames:
        raise ValueError("no atom sites (_atom_site_fract_x / _atom_site_Cartn_x) found in this CIF")
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    if any(f.molecule.cell for f in frames):
        warnings.insert(0, PERIODIC_WARNING)
    return finish(name, frames, [Job(stem(name), program="cif")], "CIF", warnings, "cif")
