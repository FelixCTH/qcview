"""Psi4 output (.out/.log) and input (.in / input.dat) files.

Finite-difference runs (frequencies(..., dertype='energy'), gradients by energies) print every
displaced geometry; of each displacement set only the reference geometry (the one at the
centre of the set) is kept.
"""

from __future__ import annotations

import re

from . import reader
from ._common import (
    BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, same_geometry, stem, symbol,
)

_BANNER = re.compile(r"Psi4: An Open-Source Ab Initio Electronic Structure Package", re.I)
_VERSION = re.compile(r"^\s*(?:Psi4\s+(\d[\w.+\-]*)|PSI\s+(4[\w.+\-]*)\s+Driver)", re.I)
_CALL = re.compile(
    r"^\s*(?:[\w,\s]+=\s*)?(?:psi4\.)?(energy|optimize|opt|frequencies|frequency|freq|gradient|"
    r"properties|property|prop|hessian|vibanal_wfn)\s*\((.*)$", re.I)
_GEOM = re.compile(r"Geometry \(in (Angstrom|Bohr)\),\s*charge\s*=\s*(-?\d+),\s*"
                   r"multiplicity\s*=\s*(\d+)", re.I)
_DISP = re.compile(r"displacement\s+(\d+)\s+of\s+(\d+)", re.I)
_ENERGIES = [
    re.compile(r"^\s*Total Energy\s*=\s*(-?\d+\.\d+)"),
    re.compile(r"^\s*\*\s*[\w()\-+/]+ total energy\s*=\s*(-?\d+\.\d+)", re.I),
    re.compile(r"^\s*(?:MP2|SCS-MP2|MP3|MP2\.5|CCSD|CCSD\(T\)|CISD|FNO-CCSD\(T\)|DF-MP2|"
               r"CEPA\(0\)) Total Energy\s*[=:]\s*(-?\d+\.\d+)", re.I),
    re.compile(r"^\s*Total Energy\s*\(a\.u\.\)\s*:?\s*=?\s*(-?\d+\.\d+)"),
]
_FINAL_ENERGY = re.compile(r"Final energy is\s+(-?\d+\.\d+)")
_OPT_DONE = re.compile(r"Optimization is complete|OPTKING.*converged|Converged in \d+ steps",
                       re.I)

_OPT_CALLS = ("optimize", "opt")
_FREQ_CALLS = ("frequencies", "frequency", "freq", "hessian", "vibanal_wfn")


def _detect_output(head, name):
    return 100 if _BANNER.search(head) else 0


def _psym(token):
    t = token.strip()
    m = re.match(r"^Gh\((\w+)\)$", t, re.I)
    if m:
        t = m.group(1)
    t = t.lstrip("@")
    return symbol(re.sub(r"[\d_].*$", "", t) or t)


def _calls(lines):
    out = []
    depth = 0
    for raw in lines:
        s = raw.split("#", 1)[0]
        if not s.strip():
            continue
        if depth == 0:
            m = _CALL.match(s)
            if m:
                out.append((m.group(1).lower(), " ".join(s.split())))
        depth += s.count("{") - s.count("}")
        depth = max(depth, 0)
    return out


# ---------------------------------------------------------------- output

@reader("psi4-out", "Psi4 output", (".out", ".log"), _detect_output)
def parse_psi4_output(text, name="psi4.out"):
    lines = text.splitlines()
    n = len(lines)
    frames, warnings = [], []
    version = None
    echo = []
    jobs = []
    calls = []
    disp = {}            # id(frame) -> displacement set number
    st = dict(job=-1, disp_set=0, disp_k=None, disp_n=None, converged=False,
              energy_seen=False)

    def make_jobs():
        if calls:
            for k, (func, text_) in enumerate(calls):
                jobs.append(Job(stem(name) if k == 0 else f"{stem(name)} #{k + 1}",
                                echo if k == 0 else [], program="psi4", route=text_))
        else:
            jobs.append(Job(stem(name), echo, program="psi4"))
        st["job"] = 0

    def advance():
        if st["job"] + 1 < len(jobs):
            st["job"] += 1
            st.update(converged=False, energy_seen=False, disp_k=None, disp_n=None)

    def cur_call():
        return calls[st["job"]][0] if calls and st["job"] < len(calls) else ""

    def last_frame():
        return frames[-1] if frames and frames[-1].job == st["job"] else None

    i = 0
    while i < n:
        line = lines[i]
        if version is None:
            m = _VERSION.match(line)
            if m:
                version = m.group(1) or m.group(2)

        if "==> Input File <==" in line:
            k = i + 1
            while k < n and not lines[k].startswith("-----"):
                k += 1
            k += 1
            while k < n and not lines[k].startswith("-----"):
                echo.append(lines[k].rstrip())
                k += 1
            calls = _calls(echo)
            i = k + 1
            continue

        if not jobs and (_GEOM.search(line) or _DISP.search(line)):
            make_jobs()

        m = _DISP.search(line)
        if m and "Number of" not in line:
            k_, n_ = int(m.group(1)), int(m.group(2))
            call = cur_call()
            if call not in _FREQ_CALLS and call != "gradient" and \
                    (call not in _OPT_CALLS or st["converged"]) and \
                    (st["energy_seen"] or st["converged"]) and k_ == 1:
                advance()
            if k_ == 1 or st["disp_k"] is None or k_ < st["disp_k"]:
                st["disp_set"] += 1
            st["disp_k"], st["disp_n"] = k_, n_
            i += 1
            continue

        m = _GEOM.search(line)
        if m:
            unit = BOHR_TO_ANGSTROM if m.group(1).lower() == "bohr" else 1.0
            charge, mult = int(m.group(2)), int(m.group(3))
            k = i + 1
            while k < n and (not lines[k].strip() or "Center" in lines[k] or
                             set(lines[k].strip()) <= set("- ")):
                k += 1
            symbols, coords = [], []
            while k < n:
                parts = lines[k].split()
                if len(parts) < 4:
                    break
                try:
                    xyz = [ffloat(v) * unit for v in parts[1:4]]
                except ValueError:
                    break
                symbols.append(_psym(parts[0]))
                coords.append(xyz)
                k += 1
            i = k
            if not symbols:
                continue
            mol = Molecule(symbols, coords)
            last = last_frame()
            if last is not None and same_geometry(last.molecule, mol, 1e-6):
                if not (cur_call() in _OPT_CALLS and st["converged"] and
                        st["job"] + 1 < len(jobs)):
                    continue
                # the optimised geometry printed again by the following call
            # a new geometry: does it start the next call?
            call = cur_call()
            if last is not None and st["disp_k"] is None:
                if (call in _OPT_CALLS and st["converged"]) or \
                        (call not in _OPT_CALLS and st["energy_seen"]):
                    advance()
            jb = jobs[st["job"]]
            if jb.charge is None:
                jb.charge, jb.mult = charge, mult
            call = cur_call()
            if call in _OPT_CALLS:
                prev = max((f.cycle or 0 for f in frames if f.job == st["job"]), default=0)
                kind, cyc = "opt-cycle", None
                if st["disp_k"] is None or st["disp_k"] == 1:
                    cyc = prev + 1
                else:
                    cyc = prev
            else:
                kind, cyc = "geometry", None
            f = Frame(mol, st["job"], cyc, None, kind)
            frames.append(f)
            if st["disp_k"] is not None:
                disp[id(f)] = st["disp_set"]
            st["energy_seen"] = False
            continue

        for rx in _ENERGIES:
            m = rx.match(line)
            if m:
                last = last_frame()
                if last is not None:
                    last.energy = float(m.group(1))
                    st["energy_seen"] = True
                break
        else:
            m = _FINAL_ENERGY.search(line)
            if m and jobs:
                last = last_frame()
                if last is not None:
                    last.energy = float(m.group(1))
            elif jobs and _OPT_DONE.search(line):
                st["converged"] = True
                jobs[st["job"]].converged = True
                last = last_frame()
                if last is not None:
                    last.kind = "final"
            elif jobs and "Final optimized geometry and variables" in line:
                st["converged"] = True
                jobs[st["job"]].converged = True
                i = _final_geometry(lines, i + 1, frames, st["job"])
                continue
        i += 1

    frames = _reduce_displacements(frames, disp)
    if disp:
        warnings.append("Finite-difference displaced geometries were skipped; only the "
                        "reference geometry of each displacement set is shown.")
    if not frames and echo:
        try:
            doc = parse_psi4_input("\n".join(echo), name)
            frames = doc.frames[:1]
            warnings.append("No computed geometry found; showing the input geometry.")
        except ValueError:
            pass
    if not jobs:
        jobs = [Job(stem(name), echo, program="psi4")]
    program = f"Psi4 {version}" if version else "Psi4"
    return finish(name, frames, jobs, program, warnings, "psi4-out")


def _final_geometry(lines, i, frames, job):
    """Rows after 'Final optimized geometry and variables:' (molecule-block style)."""
    n = len(lines)
    unit = 1.0
    symbols, coords = [], []
    k = i
    while k < n and k < i + 400:
        s = lines[k].strip()
        if not s:
            if symbols:
                break
            k += 1
            continue
        low = s.lower()
        if low.startswith("units"):
            unit = BOHR_TO_ANGSTROM if "bohr" in low or "a.u" in low else 1.0
            k += 1
            continue
        parts = s.split()
        if len(parts) >= 4 and parts[0][0].isalpha():
            try:
                coords.append([ffloat(v) * unit for v in parts[1:4]])
                symbols.append(_psym(parts[0]))
            except ValueError:
                if symbols:
                    break
        elif symbols:
            break
        k += 1
    if symbols:
        mol = Molecule(symbols, coords)
        last = frames[-1] if frames and frames[-1].job == job else None
        if last is not None and same_geometry(last.molecule, mol, 1e-4):
            last.kind = "final"
        elif last is not None and len(last.molecule) == len(mol):
            frames.append(Frame(mol, job, last.cycle, last.energy, "final"))
    return k


def _reduce_displacements(frames, disp):
    """Keep, of each finite-difference displacement set, the geometry closest to the set's
    mean (the undisplaced reference)."""
    if not disp:
        return frames
    groups = {}
    for f in frames:
        if id(f) in disp:
            groups.setdefault(disp[id(f)], []).append(f)
    drop = set()
    for members in groups.values():
        same = [f for f in members if len(f.molecule) == len(members[0].molecule)]
        if len(same) < 2:
            continue
        nat = len(same[0].molecule)
        mean = [[sum(f.molecule.coords[a][c] for f in same) / len(same) for c in range(3)]
                for a in range(nat)]

        def dev(f):
            return sum((f.molecule.coords[a][c] - mean[a][c]) ** 2
                       for a in range(nat) for c in range(3))
        best = min(same, key=dev)
        best.note = "reference geometry of the finite-difference set"
        drop.update(id(f) for f in members if f is not best)
    return [f for f in frames if id(f) not in drop]


# ---------------------------------------------------------------- input

_MOL_START = re.compile(r"^\s*molecule\b\s*([\w-]*)\s*\{(.*)$", re.I)


def _detect_input(head, name):
    if _MOL_START.search(head) or re.search(r"^\s*molecule\b[^\n{]*\{", head, re.I | re.M):
        if _calls(head.splitlines()) or re.search(r"^\s*set\b", head, re.I | re.M):
            return 50
    return 0


def molecule_blocks(lines):
    """[(name, body lines)] of the molecule { ... } blocks."""
    out = []
    i, n = 0, len(lines)
    while i < n:
        m = _MOL_START.match(lines[i])
        if m:
            body, rest = [], m.group(2)
            if "}" in rest:
                body.append(rest.split("}", 1)[0])
            else:
                if rest.strip():
                    body.append(rest)
                i += 1
                while i < n and "}" not in lines[i]:
                    body.append(lines[i])
                    i += 1
                if i < n:
                    body.append(lines[i].split("}", 1)[0])
            out.append((m.group(1), body))
        i += 1
    return out


def _parse_molecule(body):
    """(charge, mult, symbols, coords) of one molecule block."""
    from .qchem import zmatrix_to_cartesian
    unit = 1.0
    charge = mult = None
    rows = []
    for raw in body:
        s = raw.split("#", 1)[0].strip()
        if not s:
            rows.append("")
            continue
        low = s.lower()
        word = low.split()[0]
        if word == "units":
            unit = BOHR_TO_ANGSTROM if any(u in low for u in ("bohr", "au", "a.u.")) else 1.0
            continue
        if word in ("symmetry", "no_reorient", "noreorient", "no_com", "nocom", "fix_com",
                    "fix_orientation", "--"):
            continue
        if word.startswith("pubchem"):
            raise ValueError("PubChem molecule specifications cannot be read offline")
        if re.fullmatch(r"-?\d+\s+\d+", s):
            if charge is None:
                charge, mult = (int(v) for v in s.split())
            continue
        rows.append(s)
    atoms = [r for r in rows if r]
    cart = []
    for r in atoms:
        toks = r.replace(",", " ").split()
        if "=" in r or len(toks) < 4:
            cart = None
            break
        try:
            cart.append((_psym(toks[0]), [ffloat(v) * unit for v in toks[1:4]]))
        except ValueError:
            cart = None
            break
    if cart:
        return charge, mult, [c[0] for c in cart], [c[1] for c in cart]
    symbols, coords = zmatrix_to_cartesian(rows)
    return charge, mult, symbols, [[v * unit for v in c] for c in coords]


@reader("psi4-inp", "Psi4 input", (".in", ".psi4"), _detect_input)
def parse_psi4_input(text, name="input.dat"):
    lines = text.splitlines()
    blocks = molecule_blocks(lines)
    if not blocks:
        raise ValueError("no molecule { } block found in this Psi4 input")
    calls = _calls(lines)
    frames, jobs = [], []
    errors = []
    for k, (mname, body) in enumerate(blocks):
        try:
            charge, mult, symbols, coords = _parse_molecule(body)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not symbols:
            continue
        route = "; ".join(c[1] for c in calls) if k == 0 and calls else None
        jname = mname or stem(name)
        jobs.append(Job(jname, lines if not jobs else [], charge, mult, program="psi4",
                        route=route))
        frames.append(Frame(Molecule(symbols, coords), len(jobs) - 1, kind="input"))
    if not frames:
        raise ValueError(errors[0] if errors else "no atoms in the Psi4 molecule block")
    return finish(name, frames, jobs, "Psi4 input", fmt="psi4-inp")
