# qcview

A small, dependency-free Python tool for quantum chemistry results: open an output or structure
file from the common QC programs, look at the geometry in 3D, measure bond lengths / angles /
dihedrals, and edit the structure, including dragging fragments with the mouse.
It is written from scratch with the Python standard library; nothing is derived from Chemcraft.

## Run

```
python -m qcview                       # opens http://127.0.0.1:8765 in your browser
python -m qcview path\to\job.out       # opens with a file already loaded
```

or double-click `qcview.bat`. Needs Python 3.9+; no `pip install`.
The 3D view uses 3Dmol.js loaded from cdnjs, so the browser needs internet access.

## What it does

**Open** – outputs and inputs of the common programs; the format is detected from the contents.
Every printed geometry becomes a frame with its energy (optimisation cycles, scan points, IRC
points, MD steps, multi-step jobs); the energy chart and ΔE (kcal/mol) show convergence.
Use **Open…**, Ctrl+O, or drag a file onto the window.

| | Files read |
|---|---|
| Molecular QC programs | ORCA, Gaussian (log, gjf/com incl. Z-matrix, fchk), GAMESS-US, Firefly, GAMESS-UK, NWChem, Q-Chem, Psi4, Molpro, Turbomole (outputs, `coord`), Dalton (out, mol), CFOUR, Jaguar, ADF, OpenMolcas, xTB, MOPAC, Spartan, Priroda |
| Periodic codes | VASP (POSCAR/CONTCAR, OUTCAR, XDATCAR, vasprun.xml), Quantum ESPRESSO (pw.x input/output), CRYSTAL |
| Structure files | XYZ (multi-frame), Molden, MDL MOL/SDF (V2000/V3000), MOL2, PDB, CIF (with symmetry expansion), SHELX, GROMACS .gro, HyperChem .hin, Tinker |

Periodic structures show their unit cell; bonds across cell boundaries are not drawn.

**View** – rotate (drag), zoom (scroll), pan (right-drag), atom labels, hover for an atom's name.

**Measure** – click 2 atoms → distance, 3 → angle, 4 → dihedral (IUPAC sign). The Bonds,
Angles and Coordinates tabs list everything; filter by `C3`, `Pt` or an atom number; click a row
to select those atoms.

**Edit**
- *Set to* a new distance / angle / dihedral. "Move fragment" moves the smaller side of the bond
  rigidly (like Chemcraft); "Move last atom only" moves just the last selected atom (needed in rings).
- Change element, add an atom bonded to the selected one, delete atoms, add/remove a bond,
  type exact coordinates for one atom, centre the molecule.
- Undo / Redo (Ctrl+Z / Ctrl+Y), Revert to the frame as calculated.

**Fragment editing with the mouse** (the cyan atoms are the *fragment*)
1. Pick the fragment: **Shift+click** atoms to add/remove them, **Ctrl+click** an atom for its whole
   connected piece, or use the Fragment panel: *From selection*, *Bond side* (select bond A→B: everything
   on B's side), *Whole piece*.
2. Choose a mouse mode above the 3D view (or press **S** / **M** / **R**):
   - **Move fragment** – drag moves it in the screen plane, exactly following the mouse at any zoom.
   - **Rotate fragment** – drag rotates it about its centre (trackball); **Shift+drag** spins it in the
     screen plane; with exactly **two atoms selected** (a bond), dragging left/right turns the fragment
     about that bond, showing the angle turned.
   Right-drag still pans and the wheel still zooms; **Esc** cancels a drag in progress.
3. Release: the new geometry is one undoable step; bonds are recomputed, so fragments dragged
   together bond to each other.

**Group library** – select a terminal atom (e.g. an H) and *Replace / attach* puts a group in its place
along the same bond: H, F, Cl, Br, I, CH3, Et, tBu, CF3, OH, OMe, SH, NH2, NO2, CN, CHO, COOH, Ph.
Selecting a non-terminal atom attaches the group in its free direction. The new group becomes the
fragment and its bond the selection, so Rotate + drag immediately sets its conformation.

**Export** – the current geometry as an input for ORCA, Gaussian, Q-Chem, Psi4, NWChem,
GAMESS-US, Molpro, MOPAC or Turbomole, or as XYZ, MOL, PDB or POSCAR (periodic only), or all
frames as one multi-frame XYZ. When the file came from the same program, its original keywords
are kept (e.g. the ORCA `!` lines and `%` blocks, the Gaussian route and extra sections); otherwise
a default method line is written for you to edit. Charge and multiplicity are set in the panel.

## Command line

```
python -m qcview info job.out                 # jobs, frames, energies
python -m qcview bonds job.out --angles       # bond lengths and angles (last frame)
python -m qcview measure job.out 1 2 3 4      # dihedral of atoms 1-2-3-4 (1-based)
python -m qcview export job.out -o next.inp   # last geometry as a new ORCA input
```
`--frame N` picks another frame (0-based, negative counts from the end).

## Example files

`examples/` holds real ORCA 6.1.1 runs (r2SCAN-3c) with their inputs, for trying things out:

| File | What to try |
|---|---|
| `01_water_opt.out` | 6 frames: a distorted start (120°) relaxing to 104°; watch the energy chart |
| `02_ethanol_opt.out` | Select C1-C2-O3-H4 and set the dihedral to 60°; only the OH hydrogen turns |
| `03_benzene_sp.out` | Try to stretch a C-C bond: refused (ring) until you pick "Move last atom only" |
| `04_methanol_multijob.out` | Two jobs (`$new_job`): optimisation, then frequencies |
| `05_cisplatin_opt.out` | Metal complex: Pt-Cl / Pt-N bonds, Cl-Pt-Cl angle; export a new `.inp` |

```
python -m qcview examples\02_ethanol_opt.out
```

## Notes

- Bonds are guessed from covalent radii (sum + 0.4 Å); use *Toggle bond* to fix any.
  Fragment moves follow these bonds.
- Only one person/session at a time; the server listens on 127.0.0.1 only.
- Tests: `python -m unittest discover -s tests -t .` (format tests use the Chemcraft sample files
  in `C:\Chemcraft\samples` when present and are skipped otherwise).
- If two copies are started, the second uses the next free port. If the code changes on disk
  while a server is running, the page shows a red "restart" notice.
