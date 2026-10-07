"""Gaussian output (.log/.out), input (.gjf/.com) and formatted checkpoint (.fch/.fchk) files.

Output files: every printed geometry becomes a frame.  Within one job (link step) only one
kind of orientation block is used -- "Input orientation" if present, otherwise "Z-Matrix
orientation", otherwise "Standard orientation" -- so frames are never doubled.  Each frame
gets the highest-level energy printed for that geometry (see ``_ENERGY_PATTERNS``).

Input files: Link0, route, title, charge/multiplicity and a Cartesian or Z-matrix molecule
specification (variables, constants, dummy atoms, labels, ONIOM/fragment/isotope decorations).
"""

from __future__ import annotations

import math
import re

from . import reader
from ._common import (BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, same_geometry,
                      stem)
from ..elements import SYMBOLS, normalize_symbol
from ..geometry import add, cross, dot, norm, scale, sub, unit

PROGRAM = "gaussian"


# ================================================================ shared helpers

def _element(label):
    """Element symbol of a Gaussian atom label; None for a dummy atom, "TV" for a
    translation vector, "X" for a ghost (Bq) atom.

    Accepts 'C', 'C1', 'CL3', '6', 'C-C_3' (ONIOM type), 'C-Bq' and labels whose
    parenthesised part ('C(Iso=13)', 'C(Fragment=1)') was already removed."""
    parts = label.split("-")
    if any(p.lower() == "bq" for p in parts[1:]):
        return "X"
    name = parts[0]
    if not name:
        raise ValueError(f"bad atom label {label!r}")
    if name.isdigit():
        z = int(name)
        if 0 < z < len(SYMBOLS):
            return SYMBOLS[z]
        raise ValueError(f"bad atomic number {label!r}")
    letters = ""
    for ch in name:
        if not ch.isalpha():
            break
        letters += ch
    low = letters.lower()
    if low == "bq":
        return "X"
    if low == "tv":
        return "TV"
    sym = normalize_symbol(letters)
    return None if sym == "X" else sym


def _route_kinds(route):
    """Short job description from a route ('opt freq', 'irc', 'sp', ...)."""
    low = (route or "").lower()
    kinds = [word for word, pat in (
        ("irc", r"\birc\b"), ("scan", r"\bscan\b"), ("opt", r"\bopt\b"), ("freq", r"\bfreq\b"),
        ("md", r"\b(bomd|admp)\b"), ("nmr", r"\bnmr\b"), ("td", r"\b(td|tda|cis)\b"))
        if re.search(pat, low)]
    return " ".join(kinds) or "sp"


def _job_names(jobs, name):
    if len(jobs) == 1:
        jobs[0].name = stem(name)
    else:
        for k, job in enumerate(jobs):
            job.name = f"Job {k + 1} ({_route_kinds(job.route)})"


# ================================================================ Z-matrix

def _place(a, b, c, r, theta, phi):
    """Point d with |d-a| = r, angle d-a-b = theta and dihedral d-a-b-c = phi (radians,
    IUPAC sign, as measured by geometry.dihedral)."""
    bc = unit(sub(a, b))
    n = cross(sub(b, c), bc)
    if norm(n) < 1e-8:
        raise ValueError("Z-matrix reference atoms are collinear; the dihedral is undefined")
    n = unit(n)
    m = cross(n, bc)
    d = (-r * math.cos(theta), r * math.sin(theta) * math.cos(phi),
         r * math.sin(theta) * math.sin(phi))
    return add(a, add(add(scale(bc, d[0]), scale(m, d[1])), scale(n, d[2])))


def _place_two_angles(a, b, c, r, alpha, beta, sign):
    """Point d with |d-a| = r, angle d-a-b = alpha and angle d-a-c = beta (radians); sign
    (+1/-1) picks the side: the triple product (b-a) x (c-a) . (d-a) gets that sign."""
    e1 = unit(sub(b, a))
    e2 = unit(sub(c, a))
    cos_g = dot(e1, e2)
    f = sub(e2, scale(e1, cos_g))
    sin_g = norm(f)
    if sin_g < 1e-8:
        raise ValueError("Z-matrix reference atoms are collinear; two-angle position undefined")
    f = scale(f, 1.0 / sin_g)
    n = cross(e1, f)
    p = math.cos(alpha)
    q = (math.cos(beta) - p * cos_g) / sin_g
    s2 = 1.0 - p * p - q * q
    if s2 < -1e-8:
        raise ValueError("Z-matrix: the two bond angles cannot be satisfied simultaneously")
    s = math.sqrt(max(s2, 0.0)) * (1 if sign > 0 else -1)
    return add(a, scale(add(add(scale(e1, p), scale(f, q)), scale(n, s)), r))


def zmatrix_to_cartesian(rows):
    """Cartesian coordinates for a (possibly mixed) Z-matrix.

    Each row is ``(refs, values, flag)``:
      * ``refs = None``: Cartesian atom, ``values = (x, y, z)``;
      * otherwise ``refs`` holds 0-based indices of 0-3 earlier atoms and ``values`` the
        matching distance (Angstrom), bond angle and dihedral (degrees).  With ``flag`` +1/-1
        the third value is a second bond angle (new-a-c) instead of a dihedral.
    Orientation: first atom at the origin, second on +z, third in the xz plane (x > 0 side).
    """
    coords = []
    for k, (refs, values, flag) in enumerate(rows):
        if refs is None:
            coords.append([float(v) for v in values])
            continue
        for ref in refs:
            if not 0 <= ref < k:
                raise ValueError(f"Z-matrix atom {k + 1} refers to atom {ref + 1}, "
                                 "which is not defined before it")
        if len(set(refs)) != len(refs):
            raise ValueError(f"Z-matrix atom {k + 1} uses the same reference atom twice")
        if len(refs) == 0:
            coords.append([0.0, 0.0, 0.0])
        elif len(refs) == 1:
            coords.append(add(coords[refs[0]], [0.0, 0.0, values[0]]))
        elif len(refs) == 2:
            a, b = coords[refs[0]], coords[refs[1]]
            axis = unit(sub(a, b))
            helper = [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]
            coords.append(_place(a, b, add(b, helper), values[0],
                                 math.radians(values[1]), 0.0))
        else:
            a, b, c = (coords[i] for i in refs)
            if flag:
                coords.append(_place_two_angles(a, b, c, values[0], math.radians(values[1]),
                                                math.radians(values[2]), flag))
            else:
                coords.append(_place(a, b, c, values[0], math.radians(values[1]),
                                     math.radians(values[2])))
    return coords


_PARENS = re.compile(r"\([^)]*\)")
_LAYER = {"H", "M", "L"}


def _is_int(tok):
    return re.fullmatch(r"[-+]?\d+", tok) is not None


def _is_real_number(tok):
    """A number written with a decimal point or exponent (never a Z-matrix reference)."""
    if _is_int(tok):
        return False
    try:
        ffloat(tok)
        return True
    except ValueError:
        return False


def _value(tok, variables):
    try:
        return ffloat(tok)
    except ValueError:
        pass
    sign = 1.0
    name = tok
    if tok[:1] in "+-":
        sign, name = (-1.0 if tok[0] == "-" else 1.0), tok[1:]
    for key in (name, name.lower()):
        if key in variables:
            return sign * variables[key]
    raise ValueError(f"undefined Z-matrix variable {tok!r}")


def _variables(lines):
    """name -> value from variable/constant sections ('R1 1.09', 'A1=109.5', 'D1 = 120. F').
    The first definition of a name wins; lines that do not look like definitions are skipped."""
    out = {}
    for raw in lines:
        line = raw.split("!", 1)[0].replace("=", " ").replace(",", " ").strip()
        parts = line.split()
        if len(parts) < 2 or not parts[0][0].isalpha():
            continue
        try:
            val = ffloat(parts[1])
        except ValueError:
            continue
        out.setdefault(parts[0], val)
        out.setdefault(parts[0].lower(), val)
    return out


def molecule_from_spec(atom_lines, extra_lines=(), length_unit=1.0, radians=False):
    """Molecule from Gaussian molecule-specification lines (Cartesian, Z-matrix or mixed).

    ``extra_lines`` are the lines after the specification, searched for variable and
    constant definitions.  Dummy atoms are dropped; three TV lines become the cell."""
    variables = _variables(extra_lines)
    labels = {}
    rows, elems = [], []
    angle = (lambda v: math.degrees(v)) if radians else (lambda v: v)
    for raw in atom_lines:
        line = _PARENS.sub("", raw.split("!", 1)[0]).replace(",", " ").replace("\t", " ")
        tok = line.split()
        if not tok:
            continue
        k = len(rows)
        elem = _element(tok[0])
        n = len(tok)

        def ref(t):
            if _is_int(t):
                return int(t) - 1
            if t in labels:
                return labels[t]
            if t.lower() in labels:
                return labels[t.lower()]
            raise ValueError(f"Z-matrix atom {k + 1}: unknown reference atom {t!r}")

        if n == 1:
            row = ((), (), 0)
        elif n >= 5 and _is_int(tok[1]) and int(tok[1]) <= 0:
            row = (None, tuple(_value(t, variables) * length_unit for t in tok[2:5]), 0)
        elif n == 4 or (n >= 4 and _is_real_number(tok[1])) or \
                (n >= 5 and tok[4] in _LAYER and not _is_int(tok[3])):
            row = (None, tuple(_value(t, variables) * length_unit for t in tok[1:4]), 0)
        elif n == 3:
            row = ((ref(tok[1]),), (_value(tok[2], variables) * length_unit,), 0)
        elif n == 5:
            row = ((ref(tok[1]), ref(tok[3])),
                   (_value(tok[2], variables) * length_unit, angle(_value(tok[4], variables))),
                   0)
        elif n >= 7:
            flag = 0
            if n >= 8 and _is_int(tok[7]):
                flag = int(tok[7])
            row = ((ref(tok[1]), ref(tok[3]), ref(tok[5])),
                   (_value(tok[2], variables) * length_unit, angle(_value(tok[4], variables)),
                    angle(_value(tok[6], variables))), flag)
        else:
            raise ValueError(f"cannot interpret molecule specification line {raw.strip()!r}")
        if row[0] is not None and elem == "TV":
            raise ValueError("translation vectors (TV) must be given as Cartesian vectors")
        labels.setdefault(tok[0], k)
        labels.setdefault(tok[0].lower(), k)
        rows.append(row)
        elems.append(elem)
    # translation vectors are not positions: keep them out of the Z-matrix build
    coords = zmatrix_to_cartesian([(None, (0.0, 0.0, 0.0), 0) if e == "TV" else r
                                   for e, r in zip(elems, rows)])
    symbols, xyz, cell = [], [], []
    for e, c, r in zip(elems, coords, rows):
        if e == "TV":
            cell.append(list(r[1]))
        elif e is not None:
            symbols.append(e)
            xyz.append(c)
    mol = Molecule(symbols, xyz)
    if len(cell) == 3:
        mol.cell = cell
    return mol


def _units(route):
    """(length factor to Angstrom, angles in radians?) from Units=... in a route."""
    m = re.search(r"\bunits\s*[=(]\s*\(?([^)\s]*)", route or "", re.I)
    opts = m.group(1).lower() if m else ""
    length = BOHR_TO_ANGSTROM if re.search(r"\b(au|bohr)\b", opts) else 1.0
    return length, bool(re.search(r"\brad", opts))


# ================================================================ input files (.gjf/.com)

_LINK1 = re.compile(r"^\s*-+\s*link1\s*-+\s*$", re.I)
_CHARGE_LINE = re.compile(r"^\s*[-+]?\d+(?:[\s,]+[-+]?\d+)+\s*$")


def _detect_input(head, name):
    """50 when the file has the full Gaussian layout: [%Link0] #route, blank, title, blank,
    charge/multiplicity (or a geom=allcheck route, which has no title section)."""
    lines = head.splitlines()
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip()[:1] in ("%", "!")):
        i += 1
    if i >= len(lines) or not re.match(r"#[nNpPtT]?(\s|$)", lines[i].lstrip()):
        return 0
    route = []
    while i < len(lines) and lines[i].strip():
        route.append(lines[i])
        i += 1
    if re.search(r"\bgeom(etry)?\s*[=(][^ ]*allcheck", " ".join(route), re.I):
        return 50
    while i < len(lines) and not lines[i].strip():
        i += 1
    while i < len(lines) and lines[i].strip():
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    return 50 if i < len(lines) and _CHARGE_LINE.match(lines[i]) else 0


def _split_links(lines):
    jobs, cur = [], []
    for line in lines:
        if _LINK1.match(line):
            jobs.append(cur)
            cur = []
        else:
            cur.append(line)
    jobs.append(cur)
    return [j for j in jobs if any(l.strip() for l in j)]


def _parse_input_job(lines):
    """(Job, Molecule or None) from the lines of one link step of an input file."""
    def is_comment(line):
        return line.lstrip().startswith("!")

    body = [l.rstrip() for l in lines if not is_comment(l)]
    i, n = 0, len(body)
    while i < n and not body[i].strip():
        i += 1
    while i < n and body[i].lstrip().startswith("%"):
        i += 1
    if i >= n or not body[i].lstrip().startswith("#"):
        raise ValueError("no route section (a line starting with '#') found")
    route_lines = []
    while i < n and body[i].strip():
        route_lines.append(body[i].strip())
        i += 1
    route = " ".join(route_lines)
    job = Job("", [l.rstrip() for l in lines], program=PROGRAM, route=route)
    geom = re.search(r"\bgeom(?:etry)?\s*[=(]\s*(\([^)]*\)|\S+)", route, re.I)
    geom_opts = geom.group(1).lower() if geom else ""
    if "allcheck" in geom_opts:
        return job, None  # title, charge and geometry all come from the checkpoint

    while i < n and not body[i].strip():
        i += 1
    title = []
    while i < n and body[i].strip():
        title.append(body[i].strip())
        i += 1
    job.title = " ".join(title)
    while i < n and not body[i].strip():
        i += 1
    if i >= n:
        return job, None
    nums = [t for t in re.split(r"[\s,]+", body[i].strip()) if t]
    try:
        job.charge, job.mult = int(nums[0]), int(nums[1])
    except (ValueError, IndexError):
        raise ValueError(f"expected charge and multiplicity, found {body[i].strip()!r}") \
            from None
    i += 1
    if "check" in geom_opts:
        return job, None  # geometry read from the checkpoint file
    atoms = []
    while i < n and body[i].strip():
        atoms.append(body[i])
        i += 1
    if not atoms:
        return job, None
    length, rad = _units(route)
    return job, molecule_from_spec(atoms, body[i:], length, rad)


@reader("gaussian-inp", "Gaussian input", (".gjf", ".com", ".gjc"), _detect_input)
def parse_gaussian_input(text, name="gaussian.gjf"):
    jobs, frames = [], []
    for k, part in enumerate(_split_links(text.splitlines())):
        job, mol = _parse_input_job(part)
        jobs.append(job)
        if mol is not None and len(mol):
            frames.append(Frame(mol, k, kind="input"))
    _job_names(jobs, name)
    return finish(name, frames, jobs, "Gaussian input", fmt="gaussian-inp")


# ================================================================ formatted checkpoint

def _detect_fchk(head, name):
    lines = head.splitlines()[:12]
    has_atoms = any(l.startswith("Number of atoms") and len(l) > 43 and l[43] == "I"
                    for l in lines)
    return 50 if has_atoms and "Current cartesian coordinates" in head else 0


def _fchk_sections(lines):
    """name -> scalar or list, from the fixed-column fchk layout (A40,3X,A1,3X,'N=',I12)."""
    per_line = {"I": 6, "R": 5, "C": 5, "L": 72, "H": 9}
    out, i, n = {}, 2, len(lines)
    while i < n:
        line = lines[i]
        i += 1
        if len(line) < 45 or line[0] == " " or line[43] not in per_line:
            continue
        key, typ, rest = line[:40].strip(), line[43], line[44:].strip()
        if rest.startswith("N="):
            count = int(rest[2:])
            nlines = -(-count // per_line[typ])
            if typ in "IR":
                vals = " ".join(lines[i:i + nlines]).split()
                conv = int if typ == "I" else ffloat
                out[key] = [conv(v) for v in vals[:count]]
            i += nlines
        else:
            try:
                out[key] = int(rest) if typ == "I" else ffloat(rest) if typ == "R" else rest
            except ValueError:
                out[key] = rest
    return out


@reader("gaussian-fchk", "Gaussian formatted checkpoint", (".fch", ".fchk"), _detect_fchk)
def parse_gaussian_fchk(text, name="gaussian.fchk"):
    lines = text.splitlines()
    if len(lines) < 3:
        raise ValueError("file too short for a formatted checkpoint")
    sec = _fchk_sections(lines)
    numbers = sec.get("Atomic numbers")
    coords = sec.get("Current cartesian coordinates")
    if not numbers or not coords or len(coords) != 3 * len(numbers):
        raise ValueError("no atomic numbers / Cartesian coordinates in this checkpoint file")
    symbols = [SYMBOLS[z] if 0 < z < len(SYMBOLS) else "X" for z in numbers]

    def molecule(flat):
        return Molecule(list(symbols), [[flat[3 * k + j] * BOHR_TO_ANGSTROM for j in range(3)]
                                        for k in range(len(symbols))])

    header = lines[1].split()
    route = None
    if len(header) >= 2:
        jobtype, method = header[0], header[1]
        basis = header[2] if len(header) > 2 else ""
        route = "#P " + method + ("/" + basis if basis else "") + \
                ("" if jobtype.upper() == "SP" else " " + jobtype)
    job = Job(stem(name), program=PROGRAM, route=route, title=lines[0].strip(),
              charge=sec.get("Charge"), mult=sec.get("Multiplicity"))

    frames = []
    for kind, word in (("opt-cycle", "Opt"), ("irc", "IRC")):
        points = []
        k = 1
        while f"{word} point {k:7d} Geometries" in sec:
            geom = sec[f"{word} point {k:7d} Geometries"]
            res = sec.get(f"{word} point {k:7d} Results for each geome") or [None]
            if len(geom) == len(coords):
                points.append(Frame(molecule(geom), 0, k, res[0], kind))
            k += 1
        if len(points) > 1:
            frames.extend(points)
    current = Frame(molecule(coords), 0, None, sec.get("Total Energy"), "geometry")
    if not frames or not same_geometry(frames[-1].molecule, current.molecule):
        frames.append(current)
    return finish(name, frames, [job], "Gaussian formatted checkpoint", fmt="gaussian-fchk")


# ================================================================ output files

def _detect_output(head, name):
    banner = ("Entering Gaussian System" in head
              or re.search(r"This is (part of )?the Gaussian\(R\)", head) is not None
              or ("Gaussian, Inc." in head and "Cite this work as" in head))
    if banner:
        # xtb writes Gaussian-98-style frequency files; leave them to an xtb reader if any
        return 50 if "generated by the xtb code" in head else 100
    # banner-less Gaussian tables, e.g. the output of the freqchk utility
    if "Harmonic frequencies (cm**-1), IR intensities" in head and \
            re.search(r"^ Center\s+Atomic\s.*Coordinates \(Angstroms\)", head, re.M):
        return 50
    return 0


# Energy lines and their priority: a higher-level energy replaces a lower one for the same
# geometry, an equal one replaces the earlier (e.g. SCF re-done after a stability check).
# Order: G03 semi-empirical "Energy=" < SCF Done < MP2 < MP3 < MP4 < QCISD(T)/CCSD(T)
# < excited-state total energy (TD/CIS, the state being optimised) < counterpoise < ONIOM.
_NUM = r"([-+]?\d*\.\d+(?:[DdEe][-+]?\d+)?)"
_ENERGY_PATTERNS = [
    (re.compile(r"SCF Done:\s+E\(.*?\)\s*=\s*" + _NUM), 1),
    (re.compile(r"\bEUMP2\s*=\s*" + _NUM), 2),
    (re.compile(r"\bEUMP3\s*=\s*" + _NUM), 3),
    (re.compile(r"\bUMP4\(DQ\)\s*=\s*" + _NUM), 4),
    (re.compile(r"\bUMP4\(SDQ\)\s*=\s*" + _NUM), 5),
    (re.compile(r"\bUMP4\(SDTQ\)\s*=\s*" + _NUM), 6),
    (re.compile(r"\b(?:QCISD|CCSD)\(T\)\s*=\s*" + _NUM), 7),
    (re.compile(r"Total Energy, E\(.*?\)\s*=\s*" + _NUM), 8),
    (re.compile(r"Counterpoise: corrected energy\s*=\s*" + _NUM), 9),
    (re.compile(r"ONIOM: extrapolated energy\s*=\s*" + _NUM), 10),
]
_ENERGY_KEYS = ("UMP", "(T)", "Total Energy, E(", "Counterpoise:", "ONIOM:")
_SEMIEMPIRICAL = re.compile(r"^ Energy=\s*" + _NUM + r"\s+NIter=")
_STEP = re.compile(r"Step number\s+(\d+)\s+out of a maximum of\s+\d+"
                   r"(?:\s+on scan point\s+(\d+)\s+out of\s+\d+)?")
_IRC_G03 = re.compile(r"-- Optimized point #\s*(\d+) Found")
_IRC_G09 = re.compile(r"Point Number:\s*(\d+)\s+Path Number:\s*(\d+)")
_NET_COORD = re.compile(r"NET REACTION COORDINATE UP TO THIS POINT\s*=\s*" + _NUM)
_CHARGE = re.compile(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)")
_VERSION = re.compile(r"^\s*Gaussian (\d\d), Revision ([^,\s]+)")
_VERSION_SHORT = re.compile(r"^\s*Gaussian (\d\d):")
_LINK0 = re.compile(r"^ %(chk|oldchk|mem|nproc\w*|cpu|gpucpu|lindaworkers|rwf|nosave|save|"
                    r"int|d2e|kjob|subst|errorsave|scr)\b", re.I)
_DASHES = re.compile(r"^ -+\s*$")
_ORIENTATION_PREFERENCE = ("Input", "Z-Matrix", "Standard", "bare")


class _OutJob:
    """Raw events of one link step, turned into frames by ``frames()``."""

    def __init__(self, route=None, link0=()):
        self.job = Job("", program=PROGRAM, route=route)
        self.link0 = list(link0)
        self.events = []        # ("geom", otype, mol) / ("energy", prio, value) / ...
        self.otypes = set()
        self.title_wait = route is not None
        self.zmat_block = None  # (atom lines, variable lines) of "Symbolic Z-matrix"
        self.normal = False
        self.error = False
        self.irc_complete = False

    def input_lines(self):
        job = self.job
        lines = list(self.link0)
        if job.route:
            lines += [job.route, "", job.title or "", ""]
            if job.charge is not None:
                lines.append(f"{job.charge} {job.mult}")
        return lines

    def frames(self, index):
        """Frames of this job (``index`` = its position in Document.jobs)."""
        otype = next((t for t in _ORIENTATION_PREFERENCE if t in self.otypes), None)
        route = (self.job.route or "").lower()
        is_irc = re.search(r"\birc\b", route) is not None or \
            any(e[0] == "irc" for e in self.events)
        is_opt = re.search(r"\bopt\b", route) is not None
        is_md = re.search(r"\b(bomd|admp)\b", route) is not None
        # the G03 semi-empirical "Energy=" line also reports MM energies inside ONIOM jobs
        has_real_energy = any(e[0] == "energy" and e[1] > 0 for e in self.events)
        raw = []   # dicts in order
        done_pending = False
        for ev in self.events:
            tag = ev[0]
            if tag == "geom":
                if ev[1] != otype:
                    continue
                mol = ev[2]
                if raw and same_geometry(raw[-1]["mol"], mol):
                    continue  # reprint of the same geometry (e.g. after convergence)
                raw.append({"mol": mol, "energy": None, "prio": -1, "step": None,
                            "scan": None, "done": False, "irc": None,
                            "after_done": done_pending})
                done_pending = False
            elif not raw:
                continue
            elif tag == "energy":
                cur = raw[-1]
                if ev[1] >= cur["prio"] and (ev[1] > 0 or not has_real_energy):
                    cur["energy"], cur["prio"] = ev[2], ev[1]
            elif tag == "step":
                raw[-1]["step"], raw[-1]["scan"] = ev[1], ev[2]
            elif tag == "done":
                if not done_pending:
                    raw[-1]["done"] = True
                    done_pending = True
            elif tag == "irc":
                raw[-1]["irc"] = (ev[1], ev[2], ev[3])
        # Gaussian 98 reprints the converged structure after "Optimization completed" with
        # the last tiny step applied; drop such a reprint when nothing was computed for it
        raw = [d for k, d in enumerate(raw)
               if not (k and d["after_done"] and d["energy"] is None and d["step"] is None
                       and same_geometry(raw[k - 1]["mol"], d["mol"], 0.01))]
        if not raw:
            return []

        def frame(d, kind, cycle=None, note=""):
            return Frame(d["mol"], index, cycle, d["energy"], kind, note)

        if is_irc and any(d["irc"] for d in raw):
            return self._irc_frames(raw, frame)
        if any(d["scan"] is not None for d in raw):
            return self._scan_frames(raw, frame)
        if is_md:
            return [frame(d, "md", k + 1) for k, d in enumerate(raw)]
        if is_opt:
            out, last_step = [], 0
            for d in raw:
                # a geometry without its "Step number" line (truncated output) is the next step
                step = d["step"] if d["step"] is not None else last_step + 1
                last_step = step
                if d["done"]:
                    self.job.converged = True
                    out.append(frame(d, "final", step))
                else:
                    out.append(frame(d, "opt-cycle", step))
            return out
        if len(raw) == 1:
            return [frame(raw[0], "geometry")]
        return [frame(d, "frame", k + 1) for k, d in enumerate(raw)]

    def _scan_frames(self, raw, frame):
        """One frame per scan point: the converged geometry, else the last one tried."""
        groups = {}
        for d in raw:
            if d["scan"] is not None:
                groups.setdefault(d["scan"], []).append(d)
        out, all_done = [], True
        for point in sorted(groups):
            members = groups[point]
            best = next((d for d in members if d["done"]), None)
            if best is None:
                all_done = False
                out.append(frame(members[-1], "scan", point, "not converged"))
            else:
                out.append(frame(best, "scan", point))
        self.job.converged = all_done
        return out

    def _irc_frames(self, raw, frame):
        """Start geometry plus the converged IRC points, ordered along the path."""
        paths, last_net, path_id = {}, None, 0
        for d in raw:
            if not d["irc"]:
                continue
            _, path, net = d["irc"]
            if path is None:  # Gaussian 03: a new direction restarts the reaction coordinate
                if last_net is not None and net is not None and net < last_net:
                    path_id += 1
                path = path_id
            last_net = net
            paths.setdefault(path, []).append(d)
        keys = sorted(paths)
        start = raw[0]
        if len(keys) >= 2:
            ordered = list(reversed(paths[keys[0]])) + [start] + \
                [d for key in keys[1:] for d in paths[key]]
        else:
            ordered = [start] + paths[keys[0]]
        self.job.converged = self.irc_complete
        return [frame(d, "irc", k + 1, "start (TS)" if d is start else "")
                for k, d in enumerate(ordered)]


def _read_orientation(lines, i):
    """Parse an orientation table whose first dashed line is lines[i].
    Returns (Molecule or None, index after the table)."""
    n = len(lines)
    j = i + 1
    while j < n and not _DASHES.match(lines[j]):  # the column headers
        j += 1
    j += 1
    symbols, coords, cell = [], [], []
    while j < n:
        parts = lines[j].split()
        if len(parts) < 5 or not parts[0].isdigit():
            break
        try:
            z = int(parts[1])
            xyz = [float(v) for v in parts[-3:]]
        except ValueError:
            break
        if z == -2:
            cell.append(xyz)
        elif z >= 0:
            symbols.append(SYMBOLS[z] if 0 < z < len(SYMBOLS) else "X")
            coords.append(xyz)
        j += 1
    if not symbols:
        return None, j
    mol = Molecule(symbols, coords)
    if len(cell) == 3:
        mol.cell = cell
    return mol, j


def _dashed_block(lines, i, limit=40):
    """If lines[i] is a dashed rule closed by an identical rule within ``limit`` lines,
    return (content lines, index of the closing rule); otherwise None."""
    rule = lines[i].rstrip()
    for j in range(i + 1, min(i + 1 + limit, len(lines))):
        if lines[j].rstrip() == rule:
            return lines[i + 1:j], j
        if _DASHES.match(lines[j]):
            return None
    return None


def _join_wrapped(content):
    """Gaussian wraps echoed text at a fixed width without adding spaces."""
    return "".join(l[1:] if l.startswith(" ") else l for l in content).strip()


@reader("gaussian-out", "Gaussian output", (".log", ".out"), _detect_output)
def parse_gaussian_output(text, name="gaussian.log"):
    lines = text.splitlines()
    n = len(lines)
    jobs = []
    link0 = []
    version = ""
    warnings = []

    def current():
        if not jobs:
            jobs.append(_OutJob())
        return jobs[-1]

    i = 0
    while i < n:
        line = lines[i]

        if _DASHES.match(line):
            nxt = lines[i + 1] if i + 1 < n else ""
            if nxt.startswith(" #"):
                block = _dashed_block(lines, i)
                if block:
                    jobs.append(_OutJob(_join_wrapped(block[0]), link0))
                    link0 = []
                    i = block[1] + 1
                    continue
            elif jobs and jobs[-1].title_wait and jobs[-1].job.charge is None:
                block = _dashed_block(lines, i, 10)
                if block and block[0]:
                    jobs[-1].job.title = _join_wrapped(block[0])
                    jobs[-1].title_wait = False
                    i = block[1] + 1
                    continue
            i += 1
            continue

        if "orientation:" in line:
            m = re.match(r"^\s+(Input|Standard|Z-Matrix) orientation:", line)
            if m and i + 1 < n and _DASHES.match(lines[i + 1]):
                mol, i = _read_orientation(lines, i + 1)
                if mol is not None:
                    job = current()
                    job.otypes.add(m.group(1))
                    job.events.append(("geom", m.group(1), mol))
                continue
        elif line.startswith(" Center") and "Coordinates (Angstroms)" in line and i > 0 and \
                _DASHES.match(lines[i - 1]) and (i < 2 or "orientation:" not in lines[i - 2]):
            mol, i = _read_orientation(lines, i - 1)
            if mol is not None:
                job = current()
                job.otypes.add("bare")
                job.events.append(("geom", "bare", mol))
            continue

        if "SCF Done" in line or ("=" in line and any(k in line for k in _ENERGY_KEYS)):
            for pattern, prio in _ENERGY_PATTERNS:
                m = pattern.search(line)
                if m:
                    current().events.append(("energy", prio, ffloat(m.group(1))))
        elif line.startswith(" Energy=") and "NIter=" in line:
            m = _SEMIEMPIRICAL.match(line)
            if m:
                current().events.append(("energy", 0, ffloat(m.group(1))))
        elif "Step number" in line:
            m = _STEP.search(line)
            if m:
                current().events.append(("step", int(m.group(1)),
                                         int(m.group(2)) if m.group(2) else None))
        elif "Optimization completed" in line:
            current().events.append(("done",))
        elif "Optimized point #" in line:
            m = _IRC_G03.search(line)
            if m:
                net = None
                for k in range(i + 1, min(i + 60, n)):
                    mm = _NET_COORD.search(lines[k])
                    if mm:
                        net = ffloat(mm.group(1))
                        break
                current().events.append(("irc", int(m.group(1)), None, net))
        elif "Point Number:" in line:
            m = _IRC_G09.search(line)
            if m:
                current().events.append(("irc", int(m.group(1)), int(m.group(2)), None))
        elif "Reaction path calculation complete" in line or \
                "Summary of reaction path following" in line:
            current().irc_complete = True
        elif "Charge =" in line and "Multiplicity =" in line:
            job = current()
            job.title_wait = False
            if job.job.charge is None:
                m = _CHARGE.search(line)
                if m:
                    job.job.charge, job.job.mult = int(m.group(1)), int(m.group(2))
        elif line.startswith(" Symbolic Z-matrix:"):
            job = current()
            job.title_wait = False
            if job.zmat_block is None:
                job.zmat_block = _symbolic_zmatrix(lines, i + 1)
        elif line.startswith(" Normal termination of Gaussian"):
            current().normal = True
        elif line.startswith(" Error termination"):
            current().error = True
        elif line.startswith(" %") and _LINK0.match(line):
            link0.append(line.strip())
        elif not version and "Gaussian" in line:
            m = _VERSION.match(line)
            if m:
                version = f"Gaussian {m.group(1)}, Revision {m.group(2)}"
            else:
                m = _VERSION_SHORT.match(line)
                if m:
                    version = f"Gaussian {m.group(1)}"
        i += 1

    frames = []
    for k, oj in enumerate(jobs):
        frames.extend(oj.frames(k))
        oj.job.input_lines = oj.input_lines()
        if oj.error:
            warnings.append(f"Job {k + 1} ended with an error termination.")
        elif not oj.normal and oj.job.route and k == len(jobs) - 1:
            warnings.append(f"Job {k + 1} did not terminate normally (incomplete output?).")
    if not frames:
        frames = _input_geometry_fallback(jobs, warnings)
    job_list = [oj.job for oj in jobs]
    if job_list:
        _job_names(job_list, name)
    program = version or "Gaussian"
    if "generated by the xtb code" in text[:2000]:
        program = "xtb (Gaussian-format output)"
    return finish(name, frames, job_list, program, warnings, fmt="gaussian-out")


def _symbolic_zmatrix(lines, i):
    """Atom lines and variable lines of an echoed 'Symbolic Z-matrix:' section."""
    n = len(lines)

    def header(k):
        return lines[k].strip().rstrip(":").lower() in ("variables", "constants")

    while i < n and "Charge =" in lines[i]:
        i += 1
    atoms = []
    while i < n and lines[i].strip() and not header(i):
        atoms.append(lines[i])
        i += 1
    variables = []
    while True:  # "Variables:" and "Constants:" sections
        while i < n and not lines[i].strip():
            i += 1
        if i >= n or not header(i):
            break
        i += 1
        while i < n and lines[i].strip() and not header(i):
            variables.append(lines[i])
            i += 1
    return atoms, variables


def _input_geometry_fallback(jobs, warnings):
    """Frame from the echoed input geometry when no orientation table was printed."""
    for k, oj in enumerate(jobs):
        if oj.zmat_block and oj.zmat_block[0]:
            length, rad = _units(oj.job.route)
            try:
                mol = molecule_from_spec(oj.zmat_block[0], oj.zmat_block[1], length, rad)
            except ValueError:
                continue
            if len(mol):
                warnings.append("No computed geometry found; showing the input geometry.")
                return [Frame(mol, k, kind="input")]
    return []
