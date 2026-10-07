"""Command line:

    python -m qcview [file]                      open the viewer/editor in the browser
    python -m qcview info file.out               jobs, frames and energies
    python -m qcview bonds file.out [--angles]   bond lengths (and angles) of a frame
    python -m qcview measure file.out 1 2 [3 [4]]  distance / angle / dihedral (1-based atoms)
    python -m qcview export file.out -o out.gjf  write a frame as an input/structure file
                                                 (format from the extension, or --format)
"""

from __future__ import annotations

import argparse
import os
import sys

from .fileio import HARTREE_TO_KCAL, load_path, to_xyz
from .writers import WRITERS, export

COMMANDS = {"gui", "info", "bonds", "measure", "export"}


def _frame(doc, index):
    try:
        return doc.frames[index]
    except IndexError:
        sys.exit(f"frame {index} does not exist (file has {len(doc.frames)} frames)")


def _writer_for(path):
    """Writer key from the output file name (first registered writer wins for shared extensions)."""
    name = os.path.basename(path).lower()
    if name == "coord":
        return "turbomole"
    if name in ("poscar", "contcar"):
        return "poscar"
    ext = os.path.splitext(name)[1]
    for key, w in WRITERS.items():
        if w.extension and w.extension == ext:
            return key
    known = ", ".join(sorted({w.extension for w in WRITERS.values() if w.extension}))
    sys.exit(f"error: cannot tell the format from '{path}' (known: {known}); use --format")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv.insert(0, "gui")

    p = argparse.ArgumentParser(prog="python -m qcview", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gui", help="open the viewer/editor in the browser")
    g.add_argument("file", nargs="?")
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--no-browser", action="store_true")
    for name in ("info", "bonds", "measure", "export"):
        sp = sub.add_parser(name)
        sp.add_argument("file")
        if name != "info":
            sp.add_argument("--frame", type=int, default=-1, help="frame index (default: last)")
    sub.choices["bonds"].add_argument("--angles", action="store_true")
    sub.choices["measure"].add_argument("atoms", type=int, nargs="+")
    ex = sub.choices["export"]
    ex.add_argument("-o", "--output", required=True, help="output file, e.g. next.inp, next.gjf, next.xyz")
    ex.add_argument("--format", choices=sorted(WRITERS),
                    help="writer to use (default: from the extension; .inp = ORCA, .in = Q-Chem)")
    ex.add_argument("--charge", type=int)
    ex.add_argument("--mult", type=int)
    args = p.parse_args(argv)

    if args.cmd == "gui":
        from .server import serve
        serve(args.file, args.port, not args.no_browser)
        return

    try:
        doc = load_path(args.file)
    except (OSError, ValueError) as exc:
        sys.exit(f"error: {args.file}: {exc}")
    if args.cmd == "info":
        print(f"{doc.name}  ({doc.program})")
        for j in doc.jobs:
            print(f"  job {j.name}: charge {j.charge} mult {j.mult}"
                  + ("  [optimisation converged]" if j.converged else ""))
        energies = [f.energy for f in doc.frames if f.energy is not None]
        low = min(energies) if energies else 0
        for i, f in enumerate(doc.frames):
            e = "" if f.energy is None else (f"{f.energy:18.10f} Eh  "
                                             f"{(f.energy - low) * HARTREE_TO_KCAL:8.3f} kcal/mol")
            print(f"  [{i:3d}] {f.describe(doc.jobs):45s} {len(f.molecule):4d} atoms  {e}")
        for w in doc.warnings:
            print("  note:", w)
        return

    mol = _frame(doc, args.frame).molecule
    if args.cmd == "bonds":
        for i, j, d in mol.bond_table():
            print(f"{mol.label(i):>6} - {mol.label(j):<6} {d:8.4f} A")
        if args.angles:
            for i, j, k, a in mol.angle_table():
                print(f"{mol.label(i):>6} - {mol.label(j)} - {mol.label(k):<6} {a:8.2f} deg")
    elif args.cmd == "measure":
        idx = [a - 1 for a in args.atoms]
        value = mol.measure(idx)
        what = {2: "distance", 3: "angle", 4: "dihedral"}[len(idx)]
        unit = "A" if len(idx) == 2 else "deg"
        print(f"{what} {'-'.join(mol.label(i) for i in idx)} = {value:.4f} {unit}")
    elif args.cmd == "export":
        frame = _frame(doc, args.frame)
        key = args.format or _writer_for(args.output)
        if key == "xyz":
            text = to_xyz(mol, frame.describe(doc.jobs))
        else:
            try:
                text = export(key, mol, doc, frame.job, args.charge, args.mult)
            except ValueError as exc:
                sys.exit(f"error: {exc}")
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
