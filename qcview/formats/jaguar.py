"""Jaguar (Schrodinger) output (.out) and input (.in) files.

Output geometries: "Input geometry:", "new geometry:", "final geometry:" (and other
"... geometry:" headers) followed by a unit line ("angstroms"/"bohrs") and an
"atom x y z" table. Energies: "SCFE: SCF energy: ... hartrees", LMP2 totals and the
"geometry optimization step N / energy:" line of the optimiser.

Input: the &zmat section in Cartesian form (Angstrom unless &gen iunit=0 -> Bohr).
"""

from __future__ import annotations

import re

from . import reader
from ._common import BOHR_TO_ANGSTROM, Frame, Job, Molecule, ffloat, finish, stem, symbol
from .mopac import FrameList

_BANNER = re.compile(r"Jaguar version\s+([\w.]+)(?:,\s*release\s+(\w+))?", re.I)
_GEOM_HEADER = re.compile(r"^\s*(input|new|final|initial|optimized|current|symmetrized)?\s*geometry:\s*$", re.I)
_SCFE = re.compile(r"^\s*SCFE:.*?(-?\d+\.\d+)\s+hartrees")
_LMP2 = re.compile(r"^\s*(?:Total\s+)?(?:L?MP2|LMP2)\s+[Ee]nergy\.*\s*:?\s*(-?\d+\.\d+)")
_OPT_STEP = re.compile(r"^\s*geometry optimization step\s+(\d+)")
_OPT_E = re.compile(r"^\s*energy:\s+(-?\d+\.\d+)\s+hartrees")
_CHARGE = re.compile(r"^\s*net molecular charge:\s*(-?\d+)")
_MULT = re.compile(r"^\s*multiplicity:\s*(\d+)")


def _detect_output(head, name):
    return 100 if _BANNER.search(head) and "Schrodinger" in head else 0


def _label_symbol(label):
    # Jaguar labels: element + index ("O1", "H12"), sometimes with suffixes ("C1_a")
    return symbol(re.sub(r"[^A-Za-z].*$", "", label) or label)


def _geom_table(lines, i):
    n = len(lines)
    i += 1
    unit = 1.0
    symbols, coords = [], []
    while i < n:
        s = lines[i].strip()
        low = s.lower()
        if not s:
            if symbols:
                break
            i += 1
            continue
        if low in ("angstroms", "angstrom"):
            unit = 1.0
        elif low in ("bohrs", "bohr"):
            unit = BOHR_TO_ANGSTROM
        elif low.startswith("atom") and " x " in f" {low} ":
            pass
        else:
            parts = s.split()
            if len(parts) < 4 or not parts[0][0].isalpha():
                break
            try:
                xyz = [ffloat(v) * unit for v in parts[1:4]]
            except ValueError:
                break
            symbols.append(_label_symbol(parts[0]))
            coords.append(xyz)
        i += 1
    return Molecule(symbols, coords), i


@reader("jaguar-out", "Jaguar output", (".out", ".log"), _detect_output)
def parse_jaguar_output(text, name="jaguar.out"):
    lines = text.splitlines()
    frames = FrameList()
    version = ""
    charge = mult = None
    converged = False
    optimisation = False
    basis = method = None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        m = _GEOM_HEADER.match(line)
        if m:
            which = (m.group(1) or "").lower()
            mol, i = _geom_table(lines, i)
            kind = "final" if which in ("final", "optimized") else ("input" if which == "input" else "geometry")
            frames.add(mol, kind=kind)
            continue
        if not version:
            mv = _BANNER.search(line)
            if mv:
                version = mv.group(1) + (f" (release {mv.group(2)})" if mv.group(2) else "")
        m = _SCFE.match(line)
        if m:
            frames.set_energy(float(m.group(1)))
            if method is None:
                mm = re.search(r"SCF energy:\s*(.*?)\s+-?\d", line)
                method = mm.group(1).strip() if mm else None
        elif _LMP2.match(line):
            frames.set_energy(float(_LMP2.match(line).group(1)))
        elif _OPT_STEP.match(line):
            optimisation = True
        elif _OPT_E.match(line):
            frames.set_energy(float(_OPT_E.match(line).group(1)), overwrite=False)
        elif "Geometry optimization complete" in line:
            converged = True
        elif charge is None and _CHARGE.match(line):
            charge = int(_CHARGE.match(line).group(1))
        elif mult is None and _MULT.match(line):
            mult = int(_MULT.match(line).group(1))
        elif basis is None and line.strip().startswith("basis set:"):
            basis = line.split(":", 1)[1].strip()
        i += 1

    fl = frames.frames
    if optimisation:
        k = 0
        for f in fl:
            if f.kind in ("geometry", "input") and not (f is fl[-1] and converged):
                k += 1
                f.kind, f.cycle = "opt-cycle", k
        if converged and fl and fl[-1].kind != "final":
            fl[-1].kind, fl[-1].cycle = "final", None
    route = " ".join(x for x in (method, basis) if x) or None
    job = Job(stem(name), [], charge, mult, converged, "jaguar", route)
    program = f"Jaguar {version}" if version else "Jaguar"
    return finish(name, fl, [job], program, fmt="jaguar-out")


# ---------------------------------------------------------------- input file

_SECTION = re.compile(r"^\s*&(\w*)\s*(.*)$")


def _sections(lines):
    """{name: [lines]} of the &name ... & blocks of a Jaguar input file."""
    out = {}
    current = None
    for line in lines:
        m = _SECTION.match(line)
        if m:
            if current is None:
                current = m.group(1).lower()
                out.setdefault(current, [])
                rest = m.group(2).strip()
                if rest.endswith("&"):
                    out[current].append(rest[:-1])
                    current = None
                elif rest:
                    out[current].append(rest)
                if current is not None and m.group(1) == "":
                    current = None
            else:
                current = None
            continue
        if current is not None:
            if line.strip().endswith("&") and current:
                out[current].append(line.strip()[:-1])
                current = None
            else:
                out[current].append(line)
    return out


def _detect_input(head, name):
    return 50 if re.search(r"^\s*&zmat\b", head, re.I | re.M) else 0


@reader("jaguar-in", "Jaguar input", (".in",), _detect_input)
def parse_jaguar_input(text, name="jaguar.in"):
    lines = text.splitlines()
    sec = _sections(lines)
    gen = {}
    for l in sec.get("gen", []):
        for k, v in re.findall(r"(\w+)\s*=\s*(\S+)", l):
            gen[k.lower()] = v
    unit = BOHR_TO_ANGSTROM if gen.get("iunit") == "0" else 1.0
    symbols, coords = [], []
    for l in sec.get("zmat", []):
        parts = l.replace(",", " ").split()
        if not parts:
            continue
        if len(parts) < 4:
            raise ValueError("Jaguar &zmat in Z-matrix form is not supported (only Cartesian)")
        try:
            xyz = [ffloat(v) * unit for v in parts[1:4]]
        except ValueError:
            raise ValueError("Jaguar &zmat in Z-matrix form is not supported (only Cartesian)") from None
        symbols.append(_label_symbol(parts[0]))
        coords.append(xyz)
    charge = int(gen["molchg"]) if gen.get("molchg", "").lstrip("-").isdigit() else None
    mult = int(gen["multip"]) if gen.get("multip", "").isdigit() else None
    route = " ".join(x for x in (gen.get("dftname"), gen.get("basis")) if x) or None
    job = Job(stem(name), lines, charge, mult, False, "jaguar", route)
    return finish(name, [Frame(Molecule(symbols, coords), 0, None, None, "input")], [job],
                  "Jaguar input", fmt="jaguar-in")
