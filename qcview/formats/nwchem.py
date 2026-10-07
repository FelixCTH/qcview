"""NWChem output (.out/.nwo) and input (.nw) files."""

from __future__ import annotations

import re

from . import reader
from ._common import (
    BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, same_geometry, stem, symbol,
)
from .gamess import expand_symmetry, parse_point_group

_BANNER = "Northwest Computational Chemistry Package"
_VERSION = re.compile(r"Northwest Computational Chemistry Package \(NWChem\)\s+(\S+)")
_ECHO_START = re.compile(r"^=+ echo of input deck =+\s*$")
_TASK = re.compile(r"^\s*task\s+(.+?)\s*$", re.I)
_GEOM_HEADER = re.compile(r'^\s*Geometry "[^"]*" -> "[^"]*"')
_UNITS = re.compile(r"Output coordinates in (angstroms|a\.u\.|bohr)", re.I)
_GEOM_ROW = re.compile(r"^\s*\d+\s+(\S+)\s+(-?\d*\.\d+)\s+(-?\d*\.\d+)\s+(-?\d*\.\d+)\s+(-?\d*\.\d+)\s*$")
_GRAD_ROW = re.compile(r"^\s*\d+\s+(\S+)" + r"\s+(-?\d*\.\d+(?:[DdEe][-+]?\d+)?)" * 6 + r"\s*$")
_STEP = re.compile(r"^\s*Step\s+(\d+)\s*$")
_AT_LINE = re.compile(r"^@\s+(\d+)\s+(-?\d+\.\d+)")
_SCF_E = re.compile(r"^\s*Total (?:DFT|SCF|HF|RHF|UHF|ROHF) energy\s*=\s*(-?\d+\.\d+)")
_CORR_E = re.compile(
    r"^\s*(?:Total (MP2|SCS-MP2|CCSD|CCSD\(T\)|CCSD\[T\]|MP3|MP4|CC2|CISD|CR-CCSD\[T\]) energy"
    r"\s*[=:]?\s*(-?\d+\.\d+)|(CCSD|CCSD\(T\)|CCSD\[T\]|MP2|MP3|MP4) total energy / hartree\s*="
    r"\s*(-?\d+\.\d+))")
_DFT_CHARGE = re.compile(r"^\s*Charge\s*:\s*(-?\d+)")
_DFT_MULT = re.compile(r"^\s*Spin multiplicity\s*:\s*(\d+)")
_SCF_CHARGE = re.compile(r"^\s*charge\s*=\s*(-?\d*\.\d+)")
_SCF_OPEN = re.compile(r"^\s*open shells\s*=\s*(\d+)")


def _detect_output(head, name):
    return 100 if _BANNER in head or "NWChem Input Module" in head else 0


def _tag_symbol(tag):
    """Element from an NWChem tag ('C', 'C1', 'H_a', 'bqH', 'Bq1' -> X)."""
    t = tag.strip()
    if t.lower().startswith("bq"):
        rest = t[2:]
        return symbol(rest) if rest and rest[0].isalpha() else "X"
    return symbol(t)


@reader("nwchem-out", "NWChem output", (".out", ".log", ".nwo"), _detect_output)
def parse_nwchem_output(text, name="nwchem.out"):
    lines = text.splitlines()
    n = len(lines)
    frames, jobs, warnings = [], [], []
    version = None
    tasks, echo = [], []
    level = {}           # id(frame) -> energy level (1 = SCF/DFT, 2 = correlated, 3 = optimiser)
    st = dict(section=-1, job=None, opt=False, cycle=None, converged=False)
    section_job = {}

    def ensure_job():
        s = st["section"]
        if s not in section_job:
            k = len(jobs)
            route = tasks[s] if 0 <= s < len(tasks) else None
            jname = stem(name) if k == 0 else f"{stem(name)} #{k + 1}"
            jobs.append(Job(jname, echo if k == 0 else [], program="nwchem", route=route,
                            title=_title(echo)))
            section_job[s] = k
        st["job"] = section_job[s]
        return st["job"]

    def carry_geometry():
        """A task that reuses the previous geometry without printing it."""
        if st["section"] not in section_job and frames:
            prev = frames[-1]
            j = ensure_job()
            frames.append(Frame(prev.molecule.copy(), j, None, None, "geometry",
                                "geometry from the previous task"))

    def last_frame():
        j = section_job.get(st["section"])
        return frames[-1] if frames and frames[-1].job == j and j is not None else None

    def add(mol, energy=None):
        j = ensure_job()
        last = last_frame()
        if st["converged"]:
            kind, cyc = "final", (last.cycle if last is not None else None)
        elif st["opt"]:
            kind, cyc = "opt-cycle", st["cycle"]
        else:
            kind, cyc = "geometry", None
        distinct_steps = (kind == "opt-cycle" and cyc is not None and last is not None and
                          last.kind == "opt-cycle" and last.cycle not in (None, cyc))
        if last is not None and not distinct_steps and same_geometry(last.molecule, mol, 1e-6):
            if kind != "geometry":
                last.kind = kind
                if cyc is not None:
                    last.cycle = cyc
            if last.energy is None and energy is not None:
                last.energy = energy
                level[id(last)] = 1
            return
        if kind == "opt-cycle" and cyc is None:
            cyc = (last.cycle or 0) + 1 if last is not None else 1
        f = Frame(mol, j, cyc, energy, kind)
        frames.append(f)
        if energy is not None:
            level[id(f)] = 1

    last_energy = None
    i = 0
    while i < n:
        line = lines[i]
        if version is None and _BANNER in line:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)

        if _ECHO_START.match(line):
            k = i + 1
            while k < n and not re.match(r"^=+\s*$", lines[k]):
                echo.append(lines[k].rstrip())
                k += 1
            tasks = [_TASK.match(e).group(1) for e in echo
                     if _TASK.match(e) and not e.lstrip().startswith("#")]
            i = k + 1
            continue

        stripped = line.strip()
        if stripped == "NWChem Input Module":
            st.update(section=st["section"] + 1, opt=False, cycle=None, converged=False)
            last_energy = None
            i += 1
            continue
        if stripped in ("NWChem Geometry Optimization", "NWChem Saddle Point Search") or \
                stripped.startswith("NWChem Geometry Optimization"):
            st["opt"] = True
            i += 1
            continue

        m = _STEP.match(line)
        if m and st["opt"]:
            st["cycle"] = int(m.group(1)) + 1
            i += 1
            continue

        if _GEOM_HEADER.match(line):
            unit = 1.0
            k = i + 1
            while k < n and k < i + 6:
                mu = _UNITS.search(lines[k])
                if mu:
                    unit = 1.0 if mu.group(1).lower().startswith("angstrom") else BOHR_TO_ANGSTROM
                    break
                k += 1
            while k < n and not _GEOM_ROW.match(lines[k]) and k < i + 12:
                k += 1
            symbols, coords = [], []
            while k < n:
                mr = _GEOM_ROW.match(lines[k])
                if not mr:
                    break
                symbols.append(_tag_symbol(mr.group(1)))
                coords.append([float(mr.group(g)) * unit for g in (3, 4, 5)])
                k += 1
            if symbols:
                add(Molecule(symbols, coords))
            i = k
            continue

        if "ENERGY GRADIENTS" in line and st["opt"]:
            k = i + 1
            while k < n and k < i + 6 and not _GRAD_ROW.match(lines[k]):
                k += 1
            symbols, coords = [], []
            while k < n:
                mr = _GRAD_ROW.match(lines[k])
                if not mr:
                    break
                symbols.append(_tag_symbol(mr.group(1)))
                coords.append([ffloat(mr.group(g)) * BOHR_TO_ANGSTROM for g in (2, 3, 4)])
                k += 1
            if symbols:
                add(Molecule(symbols, coords), last_energy)
            i = k
            continue

        if "Optimization converged" in line and st["section"] in section_job:
            st["converged"] = True
            jobs[section_job[st["section"]]].converged = True
            last = last_frame()
            if last is not None:
                last.kind = "final"
            i += 1
            continue

        m = _AT_LINE.match(line)
        if m and st["opt"]:
            last = last_frame()
            if last is not None and (last.cycle is None or last.cycle == int(m.group(1)) + 1):
                value = float(m.group(2))
                if last_energy is not None and abs(last_energy - value) < 6e-9:
                    value = last_energy
                if not (last.energy is not None and abs(last.energy - value) < 6e-9):
                    last.energy = value
                level[id(last)] = 3
            i += 1
            continue

        m = _SCF_E.match(line)
        if m:
            carry_geometry()
            last_energy = float(m.group(1))
            last = last_frame()
            if last is not None and last.energy is None:
                last.energy = last_energy
                level[id(last)] = 1
            i += 1
            continue

        m = _CORR_E.match(line)
        if m:
            carry_geometry()
            value = float(m.group(2) or m.group(4))
            last_energy = value
            last = last_frame()
            if last is not None and level.get(id(last), 0) < 2:
                last.energy = value
                level[id(last)] = 2
            i += 1
            continue

        if st["section"] in section_job:
            jb = jobs[section_job[st["section"]]]
            if jb.charge is None:
                m = _DFT_CHARGE.match(line) or _SCF_CHARGE.match(line)
                if m:
                    jb.charge = int(round(float(m.group(1))))
            if jb.mult is None:
                m = _DFT_MULT.match(line)
                if m:
                    jb.mult = int(m.group(1))
                else:
                    m = _SCF_OPEN.match(line)
                    if m:
                        jb.mult = int(m.group(1)) + 1
        i += 1

    defaults = _task_defaults(echo)
    for s_idx, j_idx in section_job.items():
        if 0 <= s_idx < len(defaults):
            charge, mult = defaults[s_idx]
            jb = jobs[j_idx]
            jb.charge = jb.charge if jb.charge is not None else charge
            jb.mult = jb.mult if jb.mult is not None else mult
    if not frames and echo:
        try:
            doc = parse_nwchem_input("\n".join(echo), name)
        except ValueError:
            doc = None
        if doc is not None:
            warnings.append("No computed geometry found; showing the input geometry.")
            frames = doc.frames[:1]
            jobs = [doc.jobs[doc.frames[0].job]]
            frames[0].job = 0
    program = f"NWChem {version}" if version else "NWChem"
    return finish(name, frames, jobs, program, warnings, "nwchem-out")


def _task_defaults(lines):
    """(charge, mult) in effect at each task line of an input deck."""
    out, charge, mult = [], None, None
    for raw in lines:
        s = raw.split("#", 1)[0].strip()
        mc = re.match(r"^charge\s+(-?\d+)", s, re.I)
        if mc:
            charge = int(mc.group(1))
        mm = re.match(r"^mult\s+(\d+)", s, re.I)
        if mm:
            mult = int(mm.group(1))
        ms = re.match(r"^(singlet|doublet|triplet|quartet|quintet)", s, re.I)
        if ms:
            mult = ["singlet", "doublet", "triplet", "quartet", "quintet"].index(
                ms.group(1).lower()) + 1
        if _TASK.match(s):
            out.append((charge, mult))
    return out


def _title(echo):
    for e in echo:
        m = re.match(r'^\s*title\s+"?([^"]*)"?\s*$', e, re.I)
        if m:
            return m.group(1).strip() or None
    return None


# ---------------------------------------------------------------- input

_GEOM_START = re.compile(r"^\s*geometry\b(.*)$", re.I)
_UNIT_SCALE = {"angstrom": 1.0, "angstroms": 1.0, "an": 1.0, "au": BOHR_TO_ANGSTROM,
               "atomic": BOHR_TO_ANGSTROM, "bohr": BOHR_TO_ANGSTROM, "a.u.": BOHR_TO_ANGSTROM,
               "nm": 10.0, "nanometers": 10.0, "pm": 0.01, "picometers": 0.01}


def _detect_input(head, name):
    if re.search(r"^\s*geometry\b", head, re.I | re.M) and \
            re.search(r"^\s*task\s+\w+", head, re.I | re.M):
        return 50
    return 0


def _read_geometry_block(block, options):
    """Atoms of one 'geometry ... end' block -> (symbols, coords) in Angstrom."""
    opts = options.lower().split()
    unit = 1.0
    for k, o in enumerate(opts):
        if o == "units" and k + 1 < len(opts):
            unit = _UNIT_SCALE.get(opts[k + 1], None)
            if unit is None:
                raise ValueError(f"unknown NWChem geometry units '{opts[k + 1]}'")
    symbols, coords = [], []
    group = None
    zmat, zrows, in_vars, variables = False, [], False, {}
    for raw in block:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        word = low.split()[0]
        if zmat:
            if word == "end":
                zmat = False
            elif word in ("variables", "constants"):
                in_vars = True
            elif in_vars:
                toks = line.replace("=", " ").split()
                if len(toks) >= 2:
                    variables[toks[0]] = ffloat(toks[1])
            else:
                zrows.append(line)
            continue
        if word == "load":
            raise ValueError("the geometry is loaded from an external file; open the output")
        if word == "symmetry":
            toks = line.split()[1:]
            toks = [t for t in toks if t.lower() not in ("group",)]
            if toks and not toks[0].lower().startswith(("tol", "print")):
                group = parse_point_group(toks[0])
            continue
        if word in ("zmatrix", "zmt"):
            zmat = True
            continue
        if word in ("system", "lattice_vectors", "lat_a", "lat_b", "lat_c"):
            raise ValueError("periodic NWChem geometries are not supported")
        toks = line.split()
        if len(toks) >= 4:
            try:
                xyz = [ffloat(v) * unit for v in toks[1:4]]
            except ValueError:
                continue  # other directives (zcoord, autoz, ...)
            symbols.append(_tag_symbol(toks[0]))
            coords.append(xyz)
    if zrows:
        from .qchem import zmatrix_to_cartesian
        zs, zc = zmatrix_to_cartesian(zrows, variables)
        zc = [[v * unit for v in c] for c in zc]
        symbols, coords = symbols + zs, coords + zc
    if group is not None and symbols:
        symbols, coords = expand_symmetry(symbols, coords, *group)
    return symbols, coords


@reader("nwchem-inp", "NWChem input", (".nw", ".nwi"), _detect_input)
def parse_nwchem_input(text, name="nwchem.nw"):
    lines = text.splitlines()
    geometries = []       # (line index, symbols, coords)
    tasks = []            # (line index, task text)
    charge = None
    mult = None
    errors = []
    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        s = raw.split("#", 1)[0].strip()
        m = _GEOM_START.match(s)
        if m:
            block = []
            i += 1
            while i < n and lines[i].split("#", 1)[0].strip().lower() != "end":
                block.append(lines[i])
                i += 1
            try:
                symbols, coords = _read_geometry_block(block, m.group(1))
                if symbols:
                    geometries.append((i, symbols, coords))
            except ValueError as exc:
                errors.append(str(exc))
            i += 1
            continue
        mt = _TASK.match(s)
        if mt:
            tasks.append((i, mt.group(1)))
        mc = re.match(r"^charge\s+(-?\d+)", s, re.I)
        if mc:
            charge = int(mc.group(1))
        mm = re.match(r"^mult\s+(\d+)", s, re.I)
        if mm and mult is None:
            mult = int(mm.group(1))
        i += 1
    if not geometries:
        raise ValueError(errors[0] if errors else "no geometry block found in this NWChem input")
    frames, jobs = [], []
    title = _title(lines)
    if not tasks:
        tasks = [(n, None)]
    used = set()
    defaults = _task_defaults(lines)
    for k, (pos, task) in enumerate(tasks):
        geom = None
        for g in geometries:
            if g[0] < pos:
                geom = g
        if geom is None:
            continue
        jname = stem(name) if not jobs else f"{stem(name)} #{len(jobs) + 1}"
        tc, tm = defaults[k] if k < len(defaults) else (charge, mult)
        jobs.append(Job(jname, lines if not jobs else [], tc, tm, program="nwchem",
                        route=task, title=title))
        if id(geom) in used and frames and frames[-1].molecule.symbols == geom[1]:
            frames.append(Frame(Molecule(list(geom[1]), [list(c) for c in geom[2]]),
                                len(jobs) - 1, kind="input"))
        else:
            frames.append(Frame(Molecule(geom[1], geom[2]), len(jobs) - 1, kind="input"))
        used.add(id(geom))
    if not frames:
        raise ValueError("no geometry defined before the first task")
    return finish(name, frames, jobs, "NWChem input", fmt="nwchem-inp")
