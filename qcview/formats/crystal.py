"""CRYSTAL (Torino) output files and the external geometry format written as fort.34 /
optimisation step files (``*.opt``, ``optc*``, ``*.gui``)."""

from __future__ import annotations

import re

from . import reader
from ._common import Frame, Job, Molecule, ffloat, finish, same_geometry, stem
from ..elements import SYMBOLS
from .cif import (robust, IDENTITY, PERIODIC_WARNING, apply_symop, cart_to_frac, cell_from_parameters,
                  expand_symmetry, frac_to_cart)

_BANNER = re.compile(r"^\s*\*\s+CRYSTAL\d\d\s*\*", re.M)
_ENERGY = re.compile(r"TOTAL ENERGY\(.*?\)\(AU\)\(\s*\d+\)\s*(-?\d+\.\d+E[+-]\d+)")
_SCF_END = re.compile(r"== SCF ENDED.*?E\(AU\)\s*(-?\d+\.\d+E[+-]\d+)")
_OPT_END = re.compile(r"OPT END - (CONVERGED|FAILED).*?E\(AU\):\s*(-?\d+\.\d+E[+-]\d+)")
_DIM = re.compile(r"DIMENSIONALITY OF THE SYSTEM\s+(\d)")
_ATOM_ROW = re.compile(r"^\s*\d+\s+[TF]\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)")
_VERSION = re.compile(r"\*\s+(CRYSTAL\d\d)\s*\*")

_DIM_NAMES = {0: "molecule (0D)", 1: "polymer (1D)", 2: "slab (2D)", 3: "crystal (3D)"}


def _element(z):
    z = int(z) % 100  # ECP-flagged atoms are Z + 200 (or + 100)
    return SYMBOLS[z] if 0 < z < len(SYMBOLS) else "X"


def _detect_output(head, name):
    if _BANNER.search(head) or "CRYSTAL.UNITO.IT" in head.upper():
        return 100
    return 0


def _periodic_note(dim):
    if dim == 3:
        return PERIODIC_WARNING
    if dim == 0:
        return None
    return (f"Periodic {_DIM_NAMES[dim]}: lattice vectors are only defined along {dim} "
            "direction(s), so no unit cell is drawn; showing the atoms of one cell.")


@reader("crystal-out", "CRYSTAL output", (".out", ".log", ".outp"), _detect_output)
@robust
def parse_crystal_output(text, name="crystal.out"):
    lines = text.splitlines()
    n = len(lines)
    frames, warnings = [], []
    version = ""
    dim = 3
    final_block = False
    converged = False
    params = None
    i = 0
    while i < n:
        line = lines[i]
        if not version:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)
        m = _DIM.search(line)
        if m:
            dim = int(m.group(1))
            final_block = "FINAL OPTIMIZED GEOMETRY" in line
        elif line.startswith(" LATTICE PARAMETERS") and "BOHR" in line:
            # header, 'PRIMITIVE CELL ...', column titles, values
            for k in range(1, 5):
                parts = lines[i + k].split() if i + k < n else []
                if len(parts) >= 6 and all(re.match(r"^-?\d+\.\d+$", p) for p in parts[:6]):
                    params = [float(p) for p in parts[:6]]
                    break
        elif line.startswith(" ATOMS IN THE ASYMMETRIC UNIT"):
            header = lines[i + 1].upper() if i + 1 < n else ""
            frac_axes = ["X/A" in header, "Y/B" in header, "Z/C" in header]
            j = i + 3
            syms, raw = [], []
            while j < n:
                m = _ATOM_ROW.match(lines[j])
                if not m:
                    break
                syms.append(_element(m.group(1)))
                raw.append([ffloat(m.group(k)) for k in (3, 4, 5)])
                j += 1
            if syms:
                frames.append(_frame(syms, raw, frac_axes, params, dim, final_block))
            final_block = False
            i = j
            continue
        else:
            m = _ENERGY.search(line) or _SCF_END.search(line)
            if m and frames and frames[-1].energy is None:
                frames[-1].energy = ffloat(m.group(1))
            m = _OPT_END.search(line)
            if m:
                converged = m.group(1) == "CONVERGED"
                if frames and frames[-1].energy is None:
                    frames[-1].energy = ffloat(m.group(2))
        i += 1
    if not frames:
        raise ValueError("no 'ATOMS IN THE ASYMMETRIC UNIT' geometry block found in this CRYSTAL output")
    # the final optimised geometry repeats the last optimisation point
    if len(frames) >= 2 and frames[-1].kind == "final" and same_geometry(frames[-1].molecule,
                                                                         frames[-2].molecule, 1e-5):
        energy = frames[-1].energy
        frames.pop()
        frames[-1].kind = "final"
        if frames[-1].energy is None:
            frames[-1].energy = energy
    if len(frames) == 1:
        frames[0].kind, frames[0].cycle = "geometry", None
    else:
        for k, f in enumerate(frames):
            f.cycle = k + 1
    note = _periodic_note(dim)
    if note:
        warnings.append(note)
    job = Job(stem(name), program="crystal", converged=converged)
    return finish(name, frames, [job], version or "CRYSTAL", warnings, "crystal-out")


def _frame(syms, raw, frac_axes, params, dim, final):
    if params is None and any(frac_axes):
        raise ValueError("CRYSTAL output: fractional coordinates before any lattice parameters")
    cell = None
    coords = raw
    if any(frac_axes):
        full = cell_from_parameters(*params)
        coords = []
        for r in raw:
            # fractional along periodic axes, Angstrom along non-periodic ones; the
            # standard orientation keeps non-periodic directions on the Cartesian axes
            f = [r[k] if frac_axes[k] else 0.0 for k in range(3)]
            c = frac_to_cart(f, full)
            for k in range(3):
                if not frac_axes[k]:
                    c[k] += r[k]
            coords.append(c)
        if all(frac_axes):
            cell = full
    kind = "final" if final else "opt-cycle"
    return Frame(Molecule(syms, coords, cell=cell), 0, None, None, kind)


# ---------------------------------------------------------------- fort.34 / .opt / .gui

_OPT_HEAD = re.compile(r"^\s*([0-3])\s+(\d+)\s+(\d+)(?:\s+E\s+(\S+))?")


def _detect_external(head, name):
    lines = head.splitlines()
    if len(lines) < 9 or not _OPT_HEAD.match(lines[0]):
        return 0
    try:
        for k in (1, 2, 3):
            if len(lines[k].split()) != 3:
                return 0
            [ffloat(v) for v in lines[k].split()]
        nops = int(lines[4].split()[0])
        if len(lines[4].split()) != 1 or nops < 1 or nops > 192:
            return 0
        natoms_line = lines[5 + 4 * nops].split()
        if len(natoms_line) != 1 or int(natoms_line[0]) < 1:
            return 0
        atom = lines[6 + 4 * nops].split()
        int(atom[0])
        [ffloat(v) for v in atom[1:4]]
    except (ValueError, IndexError):
        return 0
    return 50


@reader("crystal-geom", "CRYSTAL geometry (fort.34 / .opt / .gui)", (".opt", ".gui", ".34", ".f34"),
        _detect_external)
@robust
def parse_crystal_external(text, name="fort.34"):
    lines = [ln for ln in text.splitlines()]
    m = _OPT_HEAD.match(lines[0]) if lines else None
    if not m:
        raise ValueError("not a CRYSTAL external geometry file (first line: dimensionality ...)")
    dim = int(m.group(1))
    energy = ffloat(m.group(4)) if m.group(4) else None
    try:
        vecs = [[ffloat(v) for v in lines[k].split()[:3]] for k in (1, 2, 3)]
        nops = int(lines[4].split()[0])
        ops = []
        j = 5
        for _ in range(nops):
            rot = [[ffloat(v) for v in lines[j + k].split()[:3]] for k in range(3)]
            trans = [ffloat(v) for v in lines[j + 3].split()[:3]]
            ops.append((rot, trans))
            j += 4
        natoms = int(lines[j].split()[0])
        syms, coords = [], []
        for k in range(natoms):
            parts = lines[j + 1 + k].split()
            syms.append(_element(parts[0]))
            coords.append([ffloat(v) for v in parts[1:4]])
    except (ValueError, IndexError):
        raise ValueError("CRYSTAL geometry file is truncated or malformed") from None
    warnings = []
    cell = vecs if dim == 3 else None
    if nops > 1:
        # operators act on Cartesian coordinates: r' = R r + t (rows of R as written)
        if dim == 3:
            fr = [cart_to_frac(c, vecs) for c in coords]
            # the row/column convention of the written matrices is not documented reliably:
            # use the one whose expanded structure is closed under all operations
            best = None
            for transpose in (False, True):
                fops = [_cart_op_to_frac(rot, t, vecs, transpose) for rot, t in ops]
                es, ef, _ = expand_symmetry(syms, fr, fops, vecs)
                if best is None:
                    best = (es, ef)
                if _closed(es, ef, fops, vecs):
                    best = (es, ef)
                    break
            syms, fr = best
            coords = [frac_to_cart(f, vecs) for f in fr]
        elif dim == 0:
            out_s, out_c = [], []
            for s, c in zip(syms, coords):
                for rot, t in ops:
                    r = [sum(c[q] * rot[q][k] for q in range(3)) + t[k] for k in range(3)]
                    if not any(s == s2 and sum((a - b) ** 2 for a, b in zip(r, c2)) < 1e-4
                               for s2, c2 in zip(out_s, out_c)):
                        out_s.append(s)
                        out_c.append(r)
            syms, coords = out_s, out_c
        else:
            warnings.append(f"{nops} symmetry operators of a {_DIM_NAMES[dim]} were not applied; "
                            "showing the irreducible atoms only.")
    note = _periodic_note(dim)
    if note:
        warnings.insert(0, note)
    frame = Frame(Molecule(syms, coords, cell=cell), 0, None, energy, "geometry")
    return finish(name, [frame], [Job(stem(name), program="crystal")], "CRYSTAL", warnings,
                  "crystal-geom")


def _closed(syms, fracs, ops, cell):
    """True if every operation maps the atom set onto itself."""
    n = len(syms)
    for op in ops:
        es, _, _ = expand_symmetry(syms + syms, fracs + [apply_symop(op, f) for f in fracs],
                                   [IDENTITY], cell)
        if len(es) != n:
            return False
    return True


def _cart_op_to_frac(rot, t, cell, transpose=False):
    """Operator block applied to Cartesian row vectors as r'_k = sum_q r_q R[q][k] + t_k
    (or with R transposed). Return the equivalent fractional (rotation, translation)."""
    if transpose:
        rot = [[rot[k][q] for k in range(3)] for q in range(3)]
    # fractional f -> r = f.A ; r' = r.R + t ; f' = r'.A^-1 = f.(A R A^-1) + t.A^-1
    from .cif import _inverse
    inv = _inverse(cell)

    def mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    m = mul(mul(cell, rot), inv)  # row-vector form: f' = f . m
    # parse_symop/apply_symop use column form f'_k = sum_q rot[k][q] f_q -> transpose
    frot = [[m[q][k] for q in range(3)] for k in range(3)]
    ft = [sum(t[q] * inv[q][k] for q in range(3)) for k in range(3)]
    return frot, ft
