"""ORCA output (.out/.log) and input (.inp) files."""

from __future__ import annotations

import ntpath
import os
import re

from . import reader
from ._common import Document, Frame, Job, Molecule, symbol as normalize_symbol


_ECHO = re.compile(r"^\|\s*\d+>\s?(.*)$")
_CYCLE = re.compile(r"GEOMETRY OPTIMIZATION CYCLE\s+(\d+)")
_JOB_NUMBER = re.compile(r"JOB NUMBER\s+(\d+)")
_ENERGY = re.compile(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)")
_CHARGE = re.compile(r"Total Charge\s+Charge\s+\.+\s+(-?\d+)")
_MULT = re.compile(r"Multiplicity\s+Mult\s+\.+\s+(\d+)")
_VERSION = re.compile(r"Program Version\s+(\S+)")
_COORD_LINE = re.compile(r"^\s*\*\s*(xyz|int|gzmt|xyzfile|gzmtfile|pdbfile)\b(.*)$", re.I)
_NEW_JOB = re.compile(r"^\s*\$new_job\b", re.I)


def _detect_output(head, name):
    return 100 if ("O   R   C   A" in head or "* O   R   C   A *" in head) else 0


def _detect_input(head, name):
    return 20 if _COORD_LINE.search(head) and re.search(r"^\s*!", head, re.M) else 0


# ---------------------------------------------------------------- ORCA output

def _coords_from_input(lines):
    """Charge, multiplicity and inline xyz atoms from echoed/actual input lines."""
    charge = mult = None
    symbols, coords = [], []
    inside = False
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not inside:
            m = _COORD_LINE.match(line)
            if m:
                nums = m.group(2).split()
                if len(nums) >= 2:
                    try:
                        charge, mult = int(nums[0]), int(nums[1])
                    except ValueError:
                        pass
                inside = m.group(1).lower() == "xyz"
            continue
        if line == "*":
            break
        parts = line.split()
        if len(parts) >= 4:
            try:
                coords.append([float(p) for p in parts[1:4]])
                symbols.append(normalize_symbol(parts[0]))
            except ValueError:
                pass
    return charge, mult, symbols, coords


@reader("orca-out", "ORCA output", (".out", ".log"), _detect_output)
def parse_orca_output(text, name="orca.out") -> Document:
    lines = text.splitlines()
    jobs, frames, warnings = [], [], []
    pending_parts = []  # later $new_job sections of the most recent input echo
    version = ""
    job = -1
    cycle = None
    stationary = False

    def start_job(job_name, input_lines):
        nonlocal job, cycle, stationary
        charge, mult, _, _ = _coords_from_input(input_lines)
        jobs.append(Job(job_name, input_lines, charge, mult, program="orca"))
        job, cycle, stationary = len(jobs) - 1, None, False

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if stripped == "INPUT FILE":
            echo, job_name = [], f"Job {len(jobs) + 1}"
            i += 1
            while i < n and "END OF INPUT" not in lines[i]:
                if lines[i].startswith("NAME ="):
                    path = lines[i].split("=", 1)[1].strip()
                    job_name = os.path.splitext(ntpath.basename(path))[0]  # handles \ and /
                m = _ECHO.match(lines[i])
                if m:
                    echo.append(m.group(1).rstrip())
                i += 1
            parts, current = [], []
            for e in echo:
                if _NEW_JOB.match(e):
                    parts.append(current)
                    current = []
                else:
                    current.append(e)
            parts.append(current)
            start_job(job_name, parts[0])
            base_name = job_name
            pending_parts = [(f"{base_name} #{k + 2}", p) for k, p in enumerate(parts[1:])]
            i += 1
            continue

        m = _JOB_NUMBER.search(line)
        if m and "$" in line:
            number = int(m.group(1))
            if number >= 2 and number - 2 < len(pending_parts):
                start_job(*pending_parts[number - 2])
            i += 1
            continue

        if job < 0 and stripped == "CARTESIAN COORDINATES (ANGSTROEM)":
            start_job("Job 1", [])  # output without an echoed input section

        if not version:
            m = _VERSION.search(line)
            if m:
                version = m.group(1)

        m = _CYCLE.search(line)
        if m:
            cycle, stationary = int(m.group(1)), False
        elif "FINAL ENERGY EVALUATION AT THE STATIONARY POINT" in line:
            stationary = True
        elif "THE OPTIMIZATION HAS CONVERGED" in line and job >= 0:
            jobs[job].converged = True
        elif job >= 0 and jobs[job].charge is None and _CHARGE.search(line):
            jobs[job].charge = int(_CHARGE.search(line).group(1))
        elif job >= 0 and jobs[job].mult is None and _MULT.search(line):
            jobs[job].mult = int(_MULT.search(line).group(1))
        elif stripped == "CARTESIAN COORDINATES (ANGSTROEM)":
            symbols, coords = [], []
            i += 2  # skip the dashed underline
            while i < n:
                parts = lines[i].split()
                if len(parts) < 4:
                    break
                try:
                    coords.append([float(p) for p in parts[1:4]])
                except ValueError:
                    break
                symbols.append(normalize_symbol(parts[0]))
                i += 1
            if symbols:
                kind = "final" if stationary else ("opt-cycle" if cycle is not None else "geometry")
                frames.append(Frame(Molecule(symbols, coords), job, cycle, None, kind))
            continue
        else:
            m = _ENERGY.search(line)
            if m and frames and frames[-1].energy is None:
                frames[-1].energy = float(m.group(1))
        i += 1

    if not frames:
        for j_idx, j in enumerate(jobs):
            _, _, symbols, coords = _coords_from_input(j.input_lines)
            if symbols:
                frames.append(Frame(Molecule(symbols, coords), j_idx, kind="input"))
                warnings.append("No computed geometry found; showing the input geometry.")
                break
    if not frames:
        raise ValueError("no Cartesian coordinates found in this file")
    if not jobs:
        jobs.append(Job("Job 1", program="orca"))
    program = f"ORCA {version}" if version else "ORCA"
    return Document(name, frames, jobs, program, warnings, "orca-out")


@reader("orca-inp", "ORCA input", (".inp",), _detect_input)
def parse_orca_input(text, name="orca.inp") -> Document:
    lines = text.splitlines()
    charge, mult, symbols, coords = _coords_from_input(lines)
    if not symbols:
        raise ValueError("no inline '* xyz' coordinate block found in this input file")
    job = Job(os.path.splitext(os.path.basename(name))[0], lines, charge, mult, program="orca")
    return Document(name, [Frame(Molecule(symbols, coords), 0, kind="input")], [job], "ORCA input",
                    format="orca-inp")



def strip_coordinates(lines):
    """Remove coordinate sections and $new_job markers from ORCA input lines."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        bare = line.split("#", 1)[0].strip()
        m = _COORD_LINE.match(bare)
        if m:
            if not m.group(1).lower().endswith("file"):
                i += 1
                while i < len(lines) and lines[i].split("#", 1)[0].strip() != "*":
                    i += 1
            i += 1
            continue
        if re.match(r"^%coords\b", bare, re.I):
            depth = 1
            i += 1
            while i < len(lines) and depth:
                word = lines[i].split("#", 1)[0].strip().lower()
                if word == "coords":
                    depth += 1
                elif word == "end":
                    depth -= 1
                i += 1
            continue
        if _NEW_JOB.match(bare) or "END OF INPUT" in line:
            i += 1
            continue
        out.append(line)
        i += 1
    while out and not out[-1].strip():
        out.pop()
    return out


