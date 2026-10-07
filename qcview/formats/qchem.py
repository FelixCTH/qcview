"""Q-Chem output (.out) and input (.in/.inp/.qcin) files.

Also home of the generic Z-matrix helpers (``zmatrix_to_cartesian``, ``zmatrix_coords``),
which the GAMESS (COORD=ZMT) and GAMESS-UK readers reuse.
"""

from __future__ import annotations

import math
import re

from . import reader
from ._common import (
    BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, same_geometry, stem, symbol,
)
from ..geometry import place

# ---------------------------------------------------------------- Z-matrix helpers


def zmatrix_coords(entries):
    """Cartesian coordinates from numeric Z-matrix entries.

    ``entries`` is a list of reference lists: [] for the first atom, [(i, r)],
    [(i, r), (j, angle)], [(i, r), (j, angle), (k, dihedral)] with 0-based atom indices,
    distances in the caller's unit and angles in degrees. The first atom sits at the origin,
    the second on +z and the third in the xz plane (the usual convention)."""
    coords = []
    for n, refs in enumerate(entries):
        if n == 0 or not refs:
            if n and not refs:
                raise ValueError(f"Z-matrix line {n + 1} has no references")
            coords.append([0.0, 0.0, 0.0])
            continue
        for ref in refs:
            if not 0 <= ref[0] < n:
                raise ValueError(f"Z-matrix line {n + 1} refers to atom {ref[0] + 1}")
        if len(refs) == 1:
            i, r = refs[0]
            c = coords[i]
            coords.append([c[0], c[1], c[2] + r])
            continue
        (i, r), (j, a) = refs[0], refs[1]
        if len(refs) >= 3:
            k, d = refs[2]
            ref_a = coords[k]
        else:  # third atom: put it in the xz plane
            d = 0.0
            ref_a = [coords[j][0] + 1.0, coords[j][1], coords[j][2]]
            bc = [coords[i][q] - coords[j][q] for q in range(3)]
            if abs(bc[0]) > 0.9 * math.sqrt(sum(v * v for v in bc)):
                ref_a = [coords[j][0], coords[j][1] + 1.0, coords[j][2]]
        coords.append(place(ref_a, coords[j], coords[i], r, a, d))
    return coords


def _zvalue(token, variables):
    token = token.strip()
    try:
        return ffloat(token)
    except ValueError:
        pass
    sign = 1.0
    if token[:1] in "+-":
        sign, token = (-1.0 if token[0] == "-" else 1.0), token[1:]
    for key in (token, token.upper(), token.lower()):
        if key in variables:
            return sign * variables[key]
    raise ValueError(f"undefined Z-matrix variable '{token}'")


def zmatrix_to_cartesian(rows, variables=None, keep_dummies=False):
    """Gaussian-style Z-matrix text rows ('O', 'H 1 0.96', 'H 1 r 2 a', ...) -> (symbols,
    coords). Variable definitions ('r = 0.96' or 'r 0.96') may follow the atom rows.
    References may be 1-based atom numbers or atom labels. Dummy atoms (X, Du) are dropped
    unless keep_dummies."""
    variables = dict(variables or {})
    atoms, in_vars = [], False
    for raw in rows:
        line = raw.split("!", 1)[0].split("#", 1)[0].replace(",", " ").strip()
        if not line:
            in_vars = in_vars or bool(atoms)  # a blank line ends the atom rows
            continue
        toks = line.replace("=", " = ").split()
        if "=" in toks or in_vars or (atoms and len(toks) == 2):
            toks = [t for t in toks if t != "="]
            if len(toks) >= 2:
                try:
                    value = ffloat(toks[1])
                except ValueError:
                    raise ValueError(f"bad Z-matrix variable line: {line!r}") from None
                variables[toks[0]] = variables[toks[0].upper()] = value
            continue
        atoms.append(line.split())
    if not atoms:
        raise ValueError("empty Z-matrix")
    labels = {}
    symbols, entries = [], []
    for n, toks in enumerate(atoms):
        label = toks[0]
        labels.setdefault(label.upper(), n)
        refs = []
        for p in range(1, min(len(toks), 7) - 1, 2):
            ref_tok, val_tok = toks[p], toks[p + 1]
            if re.fullmatch(r"\d+", ref_tok):
                ref = int(ref_tok) - 1
            elif ref_tok.upper() in labels:
                ref = labels[ref_tok.upper()]
            else:
                raise ValueError(f"Z-matrix reference '{ref_tok}' is not an atom")
            refs.append((ref, _zvalue(val_tok, variables)))
        if len(toks) > 7 and toks[7] not in ("0",):
            raise ValueError("Z-matrix lines with two angles are not supported")
        expected = min(n, 3)
        if len(refs) != expected:
            raise ValueError(f"Z-matrix line {n + 1} needs {expected} references")
        entries.append(refs)
        symbols.append(symbol(re.sub(r"[\d_].*$", "", label) or label))
    coords = zmatrix_coords(entries)
    if keep_dummies:
        return symbols, coords
    keep = [k for k, s in enumerate(symbols) if s != "X"]
    return [symbols[k] for k in keep], [coords[k] for k in keep]


# ---------------------------------------------------------------- input sections

def sections(lines):
    """{name: [lines]} of the $name ... $end blocks of one Q-Chem job (first occurrence)."""
    out, current = {}, None
    for raw in lines:
        s = raw.strip()
        low = s.lower()
        if current is None:
            m = re.match(r"^\$(\w+)", low)
            if m and m.group(1) != "end":
                current = m.group(1)
                out.setdefault(current, [])
                continue
        else:
            if low.startswith("$end"):
                current = None
            else:
                out[current].append(raw.rstrip())
    return out


def split_jobs(lines):
    """Split Q-Chem input lines at '@@@' separators."""
    jobs, cur = [], []
    for raw in lines:
        if raw.strip().startswith("@@@"):
            jobs.append(cur)
            cur = []
        else:
            cur.append(raw)
    jobs.append(cur)
    return [j for j in jobs if any(x.strip() for x in j)]


def rem_values(sec):
    rem = {}
    for raw in sec.get("rem", []):
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        toks = line.replace("=", " ").split()
        if len(toks) >= 2:
            rem[toks[0].lower()] = toks[1]
    return rem


def route_of(rem):
    """'method/basis jobtype' summary of a $rem section."""
    if not rem:
        return None
    method = rem.get("method")
    if not method:
        ex, corr = rem.get("exchange"), rem.get("correlation")
        if ex and corr and corr.lower() != "none":
            method = corr if ex.lower() == "hf" else f"{ex}-{corr}"
        else:
            method = ex or corr
    basis = rem.get("basis")
    jobtype = (rem.get("jobtype") or "sp").lower()
    left = "/".join(x for x in (method, basis) if x)
    return " ".join(x for x in (left, jobtype) if x) or None


def molecule_of(sec):
    """(charge, mult, symbols, coords, read) from a $molecule section. Coordinates are in
    Angstrom; Z-matrices are converted."""
    body = [ln for ln in sec.get("molecule", [])]
    lines = [ln.split("!", 1)[0].rstrip() for ln in body]
    nonblank = [ln for ln in lines if ln.strip()]
    if not nonblank:
        return None, None, [], [], False
    first = nonblank[0].replace(",", " ").split()
    if first and first[0].lower() == "read":
        return None, None, [], [], True
    charge = mult = None
    try:
        charge, mult = int(first[0]), int(first[1])
    except (ValueError, IndexError):
        raise ValueError("$molecule must start with 'charge multiplicity' or 'read'") from None
    start = lines.index(nonblank[0]) + 1
    rows, frag_header = [], False
    for ln in lines[start:]:
        s = ln.strip()
        if s == "--":
            frag_header = True
            continue
        if frag_header:  # fragment charge/multiplicity line
            frag_header = False
            if re.fullmatch(r"-?\d+\s+\d+", s):
                continue
        rows.append(ln)
    atom_rows = [r for r in rows if r.strip()]
    cart = []
    for r in atom_rows:
        toks = r.replace(",", " ").split()
        if len(toks) >= 4 and _all_float(toks[1:4]):
            cart.append(toks)
        else:
            cart = None
            break
    if cart:
        return (charge, mult, [_qsym(t[0]) for t in cart],
                [[ffloat(v) for v in t[1:4]] for t in cart], False)
    symbols, coords = zmatrix_to_cartesian(rows)
    return charge, mult, symbols, coords, False


def _qsym(token):
    if re.fullmatch(r"\d+", token):
        return symbol(token)
    t = token.split("@", 1)[0]
    if t.lower().startswith("gh"):
        t = t[2:]
    return symbol(t)


def _all_float(tokens):
    try:
        for t in tokens:
            ffloat(t)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- output

_VERSION = re.compile(r"Q-Chem,?\s+(?:Version\s+)?(\d+\.\d+(?:\.\d+)?)", re.I)
_OPT_CYCLE = re.compile(r"Optimization Cycle:\s+(\d+)")
_SCF_CONV = re.compile(r"^\s*\d+\s+(-?\d+\.\d+)\s+\S+\s+.*Convergence criterion met")
_TOTAL_FINAL = re.compile(r"Total energy in the final basis set\s*=\s*(-?\d+\.\d+)")
_ENERGY_IS = re.compile(r"^\s*(?:Final energy is|Energy is)\s+(-?\d+\.\d+)")
_CORR = re.compile(
    r"^\s*(?:RI-)?(?:SCS-|SOS-)?(MP2|MP3|MP4|CCSD\(T\)|CCSD|CCD|QCISD\(T\)|QCISD|CISD|"
    r"OD|QCCD)\s+total energy\s*=\s*(-?\d+\.\d+)", re.I)
_ELECTRONS = re.compile(r"There are\s+(\d+)\s+alpha and\s+(\d+)\s+beta electrons")


def _detect_output(head, name):
    if "Welcome to Q-Chem" in head or re.search(r"Q-Chem,\s+Inc\.,", head):
        return 100
    return 0


@reader("qchem-out", "Q-Chem output", (".out", ".log", ".qcout"), _detect_output)
def parse_qchem_output(text, name="qchem.out"):
    lines = text.splitlines()
    n = len(lines)
    jobs, frames, warnings = [], [], []
    version = None
    st = {"job": -1, "jobtype": "", "cycle": None, "converged": False, "claimed": False}

    def start_job(input_lines):
        sec = sections(input_lines)
        rem = rem_values(sec)
        charge = mult = None
        try:
            charge, mult, _, _, read = molecule_of(sec)
        except ValueError:
            read = False
        if read and jobs:
            charge, mult = jobs[-1].charge, jobs[-1].mult
        jobtype = (rem.get("jobtype") or "sp").lower()
        jname = stem(name) if not jobs else f"{stem(name)} #{len(jobs) + 1}"
        jobs.append(Job(jname, input_lines, charge, mult, program="qchem",
                        route=route_of(rem), title=_comment(sec)))
        st.update(job=len(jobs) - 1, jobtype=jobtype, cycle=None, converged=False,
                  claimed=False)

    def ensure_job():
        if st["job"] < 0:
            start_job([])
        return st["job"]

    def last_frame():
        if frames and frames[-1].job == st["job"]:
            return frames[-1]
        return None

    is_opt = lambda: st.get("jobtype") in ("opt", "ts", "optimization", "pes_scan")  # noqa

    i = 0
    while i < n:
        line = lines[i]
        if version is None:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)

        if line.strip() == "User input:":
            k = i + 1
            if k < n and set(lines[k].strip()) == {"-"}:
                k += 1
            echo = []
            while k < n and not (lines[k].startswith("-----") and set(lines[k].strip()) == {"-"}):
                echo.append(lines[k].rstrip())
                k += 1
            start_job(echo)
            i = k + 1
            continue

        if "Standard Nuclear Orientation" in line:
            unit = BOHR_TO_ANGSTROM if "Bohr" in line else 1.0
            symbols, coords, i = _table(lines, i + 1, unit)
            if symbols:
                j = ensure_job()
                mol = Molecule(symbols, coords)
                last = last_frame()
                if last is not None and same_geometry(last.molecule, mol, 1e-5) and \
                        not st["converged"]:
                    continue
                if st["converged"] and last is not None and \
                        same_geometry(last.molecule, mol, 1e-5):
                    last.kind = "final"
                    continue
                if is_opt():
                    prev = max((f.cycle or 0 for f in frames if f.job == j), default=0)
                    frames.append(Frame(mol, j, prev + 1, None, "opt-cycle"))
                else:
                    frames.append(Frame(mol, j, None, None, "geometry"))
                st["claimed"] = False
            continue

        m = _OPT_CYCLE.search(line)
        if m:
            st["cycle"] = int(m.group(1))
            i += 1
            continue

        if line.strip() == "Coordinates (Angstroms)" or (
                st["converged"] and line.strip().startswith("ATOM") and
                re.match(r"^\s*ATOM\s+X\s+Y\s+Z\s*$", line)):
            k = i + 1 if line.strip().startswith("ATOM") else i + 2
            symbols, coords, i = _table(lines, k, 1.0, header=False)
            if symbols:
                j = ensure_job()
                mol = Molecule(symbols, coords)
                last = last_frame()
                kind = "final" if st["converged"] else "opt-cycle"
                if last is not None and len(last.molecule) == len(mol) and (
                        same_geometry(last.molecule, mol, 1e-5) or
                        (not st["claimed"] and not st["converged"])):
                    # the optimizer's copy of the geometry just computed
                    last.molecule = mol if not same_geometry(last.molecule, mol, 1e-5) \
                        else last.molecule
                    last.kind = kind
                    if st["cycle"] is not None:
                        last.cycle = st["cycle"]
                    st["claimed"] = True
                else:
                    cyc = st["cycle"] if st["cycle"] is not None else None
                    frames.append(Frame(mol, j, cyc, None, kind))
                    st["claimed"] = True
                st["cycle"] = None
            continue

        if "OPTIMIZATION CONVERGED" in line or "TRANSITION STATE CONVERGED" in line:
            st["converged"] = True
            if jobs:
                jobs[st["job"]].converged = True
                last = last_frame()
                if last is not None:
                    last.kind = "final"
            i += 1
            continue

        m = _SCF_CONV.match(line) or _TOTAL_FINAL.search(line)
        if m:
            last = last_frame()
            if last is not None and last.energy is None:
                last.energy = float(m.group(1))
            i += 1
            continue

        m = _CORR.match(line)
        if m:
            last = last_frame()
            if last is not None:
                last.energy = float(m.group(2))
            i += 1
            continue

        m = _ENERGY_IS.match(line)
        if m:
            last = last_frame()
            if last is not None:
                last.energy = _refine(float(m.group(1)), last.energy)
            i += 1
            continue

        m = _ELECTRONS.search(line)
        if m and jobs and jobs[st["job"]].mult is None:
            jobs[st["job"]].mult = abs(int(m.group(1)) - int(m.group(2))) + 1
        i += 1

    if not frames:
        # no geometry printed (e.g. a job that died early): fall back to the echoed input
        for j_idx, jb in enumerate(jobs):
            try:
                _, _, symbols, coords, _ = molecule_of(sections(jb.input_lines))
            except ValueError:
                continue
            if symbols:
                frames.append(Frame(Molecule(symbols, coords), j_idx, kind="input"))
                warnings.append("No computed geometry found; showing the input geometry.")
                break
    program = f"Q-Chem {version}" if version else "Q-Chem"
    return finish(name, frames, jobs, program, warnings, "qchem-out")


def _refine(coarse, precise):
    if precise is not None and abs(coarse - precise) < 6e-9 * max(1.0, abs(coarse)) + 1e-8:
        return precise
    return coarse


def _comment(sec):
    for line in sec.get("comment", []):
        if line.strip():
            return line.strip()[:200]
    return None


def _table(lines, i, unit, header=True):
    """Rows 'n Sym x y z' (optionally after a header and dashes) -> (symbols, coords, next)."""
    n = len(lines)
    if header:
        while i < n and (not lines[i].strip() or "Atom" in lines[i] or
                         set(lines[i].strip()) <= {"-"}):
            i += 1
            if i < n and re.match(r"^\s*\d+\s+\S+\s+-?\d", lines[i]):
                break
    symbols, coords = [], []
    while i < n:
        parts = lines[i].split()
        if len(parts) >= 5 and parts[0].isdigit() and _all_float(parts[2:5]):
            symbols.append(_qsym(parts[1]))
            coords.append([ffloat(v) * unit for v in parts[2:5]])
            i += 1
        else:
            break
    return symbols, coords, i


# ---------------------------------------------------------------- input

def _detect_input(head, name):
    if re.search(r"^\s*\$molecule\b", head, re.I | re.M) and \
            re.search(r"^\s*\$rem\b", head, re.I | re.M):
        return 50
    return 0


@reader("qchem-inp", "Q-Chem input", (".in", ".qcin", ".inp"), _detect_input)
def parse_qchem_input(text, name="qchem.in"):
    all_lines = text.splitlines()
    frames, jobs = [], []
    for k, part in enumerate(split_jobs(all_lines)):
        sec = sections(part)
        charge, mult, symbols, coords, read = molecule_of(sec)
        if read and jobs:
            charge, mult = jobs[-1].charge, jobs[-1].mult
        jname = stem(name) if k == 0 else f"{stem(name)} #{k + 1}"
        jobs.append(Job(jname, part, charge, mult, program="qchem",
                        route=route_of(rem_values(sec)), title=_comment(sec)))
        if symbols:
            frames.append(Frame(Molecule(symbols, coords), len(jobs) - 1, kind="input"))
        elif read and frames:
            frames.append(Frame(frames[-1].molecule.copy(), len(jobs) - 1, kind="input",
                                note="geometry read from the previous job"))
    if not frames:
        raise ValueError("no $molecule geometry found in this Q-Chem input")
    return finish(name, frames, jobs, "Q-Chem input", fmt="qchem-inp")
