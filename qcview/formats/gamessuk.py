"""GAMESS-UK output files.

Cartesian geometries come from the "molecular geometry" box and the "nuclear coordinates"
table (both in Bohr). During optimisations GAMESS-UK may print a point only as a Z-matrix
("calculation - point n"); such points are converted to Cartesians and superimposed on the
previous Cartesian geometry so the frames do not jump.
"""

from __future__ import annotations

import math
import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, stem, symbol
from .gamess import element
from .qchem import zmatrix_coords

_INPUT_SET = "GAMESS-UK Input Data Set"
_ECHO = re.compile(r"^ >>>>> ?(.*)$")
_VERSION = re.compile(r"===\s+(?:[\w-]+\s+)?version\s+(\S+)\s+===", re.I)
_POINT = re.compile(r"calculation\s+-\s+point\s+(\d+)")
_LINE_SEARCH = re.compile(r"function call\s+\d+\s+(\d+)\s+step\s+\S+\s+function\s+(\S+)")
_SUMMARY_ROW = re.compile(r"^\s*\d+\s+(\d+)\s+\d+\s+(-?\d\.\d+E[-+]\d+)\s")
_TOTAL = re.compile(r"^\s*total energy\s*=?\s*(-?\d+\.\d+)\s*$")
_CHARGE = re.compile(r"^\s*charge of molecule\s+(-?\d+)")
_MULT = re.compile(r"^\s*state multiplicity\s+(\d+)")
_BOX_ROW = re.compile(r"^\s*\*\s+(\S+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)"
                      r"\s+\d+\s+\*\s*$")


def _detect(head, name):
    if _INPUT_SET in head or "G A M E S S - U K" in head or "GAMESS-UK" in head:
        return 100
    return 0


# ---------------------------------------------------------------- superposition

def _jacobi_max_eigvec(a):
    """Eigenvector of the largest eigenvalue of a symmetric 4x4 matrix (Jacobi rotations)."""
    a = [row[:] for row in a]
    v = [[float(i == j) for j in range(4)] for i in range(4)]
    for _ in range(100):
        off = sum(a[i][j] ** 2 for i in range(4) for j in range(4) if i != j)
        if off < 1e-22:
            break
        for p in range(3):
            for q in range(p + 1, 4):
                if abs(a[p][q]) < 1e-30:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(4):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(4):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(4):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    best = max(range(4), key=lambda k: a[k][k])
    return [v[k][best] for k in range(4)]


def superimpose(mobile, reference):
    """Rotate/translate the coordinate list ``mobile`` onto ``reference`` (least squares,
    Horn's quaternion method; proper rotations only)."""
    n = len(mobile)
    cm = [sum(p[k] for p in mobile) / n for k in range(3)]
    cr = [sum(p[k] for p in reference) / n for k in range(3)]
    x = [[p[k] - cm[k] for k in range(3)] for p in mobile]
    y = [[p[k] - cr[k] for k in range(3)] for p in reference]
    s = [[sum(x[t][i] * y[t][j] for t in range(n)) for j in range(3)] for i in range(3)]
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = s
    m = [[sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
         [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
         [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
         [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]]
    q0, q1, q2, q3 = _jacobi_max_eigvec(m)
    rot = [[q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
           [2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)],
           [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3]]
    return [[sum(rot[i][k] * p[k] for k in range(3)) + cr[i] for i in range(3)] for p in x]


def _same_shape(a, b, tol=2e-3):
    """Equal interatomic distances (orientation-independent comparison)."""
    if len(a) != len(b) or a.symbols != b.symbols:
        return False
    ca, cb = a.coords, b.coords
    for i in range(len(ca)):
        for j in range(i):
            da = math.dist(ca[i], ca[j])
            db = math.dist(cb[i], cb[j])
            if abs(da - db) > tol:
                return False
    return True


# ---------------------------------------------------------------- tables

def _read_box(lines, i):
    """'molecular geometry' box rows (Bohr) starting after the title line."""
    symbols, coords = [], []
    n = len(lines)
    k = i
    while k < n and k < i + 400:
        m = _BOX_ROW.match(lines[k])
        if m:
            symbols.append(element(m.group(1), float(m.group(2))))
            coords.append([float(m.group(g)) * BOHR_TO_ANGSTROM for g in (3, 4, 5)])
        elif symbols and re.match(r"^\s*\*{20,}\s*$", lines[k]):
            break
        elif not lines[k].strip().startswith("*") and lines[k].strip() and symbols:
            break
        k += 1
    return symbols, coords, k + 1


def _read_nuclear(lines, i):
    """'nuclear coordinates' table: x y z chg tag (Bohr)."""
    n = len(lines)
    k = i
    while k < n and k < i + 8 and not ("chg" in lines[k] and "tag" in lines[k]):
        k += 1
    k += 2  # header and the '====' rule below it
    symbols, coords = [], []
    while k < n:
        parts = lines[k].split()
        if len(parts) < 5 or lines[k].strip().startswith("===="):
            break
        try:
            xyz = [ffloat(v) * BOHR_TO_ANGSTROM for v in parts[:3]]
            chg = ffloat(parts[3])
        except ValueError:
            break
        symbols.append(element(parts[4], chg))
        coords.append(xyz)
        k += 1
    return symbols, coords, k


def _read_zmatrix(lines, i):
    """'z-matrix (angstroms and degrees)' table -> (symbols incl. dummies, coords, next)."""
    n = len(lines)
    k = i + 1
    while k < n and not lines[k].strip().startswith("----"):
        k += 1
    k += 1
    symbols, entries = [], []
    while k < n:
        s = lines[k]
        if s.strip().startswith("===") or not s.strip():
            break
        toks = re.sub(r"\(\s*-?\d+\s*\)", " ", s).split()
        if len(toks) < 2 or not toks[0].isdigit():
            break
        rest = toks[2:] if toks[1].isdigit() else toks[1:]   # dummies have no centre number
        label, rest = rest[0], rest[1:]
        if len(rest) >= 7 and rest[6] not in ("0",):
            return None, None, k  # second-angle Z-matrix lines: give up on this table
        refs = []
        try:
            for p in range(0, min(len(rest), 6) - 1, 2):
                refs.append((int(rest[p]) - 1, ffloat(rest[p + 1])))
        except ValueError:
            return None, None, k
        sym = "X" if label.lower().startswith(("x", "bq")) else symbol(label)
        symbols.append(sym)
        entries.append(refs)
        k += 1
    if not symbols:
        return None, None, k
    try:
        coords = zmatrix_coords(entries)
    except ValueError:
        return None, None, k
    keep = [q for q, sy in enumerate(symbols) if sy != "X"]
    return [symbols[q] for q in keep], [coords[q] for q in keep], k


# ---------------------------------------------------------------- reader

@reader("gamessuk-out", "GAMESS-UK output", (".out", ".log"), _detect)
def parse_gamessuk_output(text, name="gamessuk.out"):
    lines = text.splitlines()
    n = len(lines)
    jobs, frames, warnings = [], [], []
    version = None
    st = {"job": -1}
    zmat = set()  # ids of frames rebuilt from a Z-matrix

    def new_job(input_lines):
        jname = stem(name) if not jobs else f"{stem(name)} #{len(jobs) + 1}"
        route, title = _route_title(input_lines)
        jobs.append(Job(jname, input_lines, program="gamessuk", route=route, title=title))
        st.update(job=len(jobs) - 1, point=None, point_frame=None, converged=False,
                  opt=bool(route and re.search(r"\b(optimi[sz]e|saddle|optxyz)", route)),
                  energies={})

    def ensure_job():
        if st["job"] < 0:
            new_job([])
        return st["job"]

    def last_frame():
        return frames[-1] if frames and frames[-1].job == st["job"] else None

    def last_cartesian():
        for f in reversed(frames):
            if f.job == st["job"] and id(f) not in zmat:
                return f
        return None

    def add_cartesian(symbols, coords):
        j = ensure_job()
        mol = Molecule(symbols, coords)
        pf = st["point_frame"]
        if pf is not None and id(pf) in zmat and _same_shape(pf.molecule, mol):
            pf.molecule = mol            # exact Cartesians replace the Z-matrix conversion
            pf.note = ""
            zmat.discard(id(pf))
            if st["converged"]:
                pf.kind = "final"
            return
        last = last_frame()
        if last is not None and _same_shape(last.molecule, mol, 1e-5):
            if st["converged"]:
                last.kind = "final"
            return
        if st["converged"]:
            kind, cyc = "final", (last.cycle if last is not None else None)
        elif st["point"] is not None and st["point_frame"] is None:
            kind, cyc = "opt-cycle", st["point"]
        else:
            kind, cyc = ("opt-cycle", None) if st["opt"] else ("geometry", None)
        f = Frame(mol, j, cyc, None, kind)
        frames.append(f)
        if st["point"] is not None and st["point_frame"] is None:
            st["point_frame"] = f

    i = 0
    while i < n:
        line = lines[i]
        if version is None:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)

        if _INPUT_SET in line:
            echo, k = [], i + 1
            while k < n and (not lines[k].strip() or lines[k].startswith(" >>>>>") or
                             set(lines[k].strip()) == {"*"}):
                m = _ECHO.match(lines[k])
                if m:
                    echo.append(m.group(1).rstrip())
                k += 1
            new_job(echo)
            i = k
            continue

        s = line.strip()
        if s == "molecular geometry":
            symbols, coords, i = _read_box(lines, i + 1)
            if symbols:
                add_cartesian(symbols, coords)
            continue
        if s == "nuclear coordinates":
            symbols, coords, i = _read_nuclear(lines, i + 1)
            if symbols:
                add_cartesian(symbols, coords)
            continue

        m = _POINT.search(line)
        if m:
            ensure_job()
            st["point"], st["point_frame"] = int(m.group(1)), None
            st["opt"] = True
            last = last_frame()
            if last is not None and last.cycle is None and not frames_has_cycle(frames, st):
                # the geometry printed before the search is the first point
                last.kind, last.cycle = "opt-cycle", st["point"]
                st["point_frame"] = last
            i += 1
            continue

        if s.startswith("z-matrix (angstroms and degrees)") and st.get("point") is not None \
                and st.get("point_frame") is None:
            symbols, coords, i = _read_zmatrix(lines, i)
            if symbols:
                ref = last_cartesian()
                if ref is not None and ref.molecule.symbols == symbols:
                    coords = superimpose(coords, ref.molecule.coords)
                f = Frame(Molecule(symbols, coords), ensure_job(), st["point"], None,
                          "opt-cycle", "from Z-matrix")
                zmat.add(id(f))
                frames.append(f)
                st["point_frame"] = f
            continue

        if st["job"] >= 0:
            jb = jobs[st["job"]]
            m = _LINE_SEARCH.search(line)
            if m:
                try:
                    st["energies"].setdefault(int(m.group(1)), ffloat(m.group(2)))
                except ValueError:
                    pass
            elif "s u m m a r y   o f   s e a r c h" in line:
                k = i + 1
                while k < n and k < i + 400:
                    mm = _SUMMARY_ROW.match(lines[k])
                    if mm:
                        st["energies"][int(mm.group(1))] = ffloat(mm.group(2))
                    elif lines[k].strip().startswith("geometry of last point"):
                        break
                    k += 1
                _apply_energies(frames, st)
                i = k
                continue
            elif "optimization converged" in line or "optimisation converged" in line:
                st["converged"] = True
                jb.converged = True
            elif _TOTAL.match(line):
                value = float(_TOTAL.match(line).group(1))
                last = last_frame()
                if last is not None and (last.energy is None or not st["opt"] or
                                         abs(last.energy - value) < 1e-6):
                    last.energy = value
            elif jb.charge is None and _CHARGE.match(line):
                jb.charge = int(_CHARGE.match(line).group(1))
            elif jb.mult is None and _MULT.match(line):
                jb.mult = int(_MULT.match(line).group(1))
        i += 1

    if st["job"] >= 0:
        _apply_energies(frames, st)
    if any(f.note == "from Z-matrix" for f in frames):
        warnings.append("Some optimisation points are printed only as Z-matrices; their "
                        "Cartesians were rebuilt and superimposed on the previous geometry.")
    program = f"GAMESS-UK {version}" if version else "GAMESS-UK"
    return finish(name, frames, jobs, program, warnings, "gamessuk-out")


def frames_has_cycle(frames, st):
    return any(f.job == st["job"] and f.cycle is not None for f in frames)


def _apply_energies(frames, st):
    """Optimiser energies per point (summary table values are the most precise)."""
    for f in frames:
        if f.job == st["job"] and f.cycle is not None and f.cycle in st["energies"]:
            e = st["energies"][f.cycle]
            if f.energy is None or abs(f.energy - e) > 1e-6:
                f.energy = e


def _route_title(input_lines):
    route_parts, title = [], None
    for k, raw in enumerate(input_lines):
        low = raw.strip().lower()
        word = low.split()[0] if low.split() else ""
        if word == "title" and k + 1 < len(input_lines):
            title = input_lines[k + 1].strip() or None
        elif word in ("runtype", "scftype", "basis", "dft", "level", "restart"):
            route_parts.append(" ".join(raw.split()))
    return ("; ".join(route_parts) or None), title
