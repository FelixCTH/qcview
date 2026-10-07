import math
import os
import unittest

from qcview.formats import load, load_path
from qcview.formats.gaussian import molecule_from_spec, zmatrix_to_cartesian
from qcview.geometry import Molecule

SAMPLES = r"C:\Chemcraft\samples\Gaussian"
ORCA_SAMPLE = r"C:\Chemcraft\samples\ORCA\Hess\carb.out"
HAVE_SAMPLES = os.path.isdir(SAMPLES)
GAUSSIAN_EXTENSIONS = (".log", ".out", ".gjf", ".com", ".fch", ".fchk")


def sample(*parts):
    return os.path.join(SAMPLES, *parts)


def angle_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- synthetic files

def orientation(kind, atoms):
    """A Gaussian orientation table; atoms = [(Z, x, y, z), ...]."""
    rule = " " + "-" * 69
    rows = [f"                         {kind} orientation:",
            rule,
            " Center     Atomic      Atomic             Coordinates (Angstroms)",
            " Number     Number       Type             X           Y           Z",
            rule]
    rows += [f" {k + 1:6d} {z:10d} {0:11d} {x:15.6f} {y:11.6f} {zz:11.6f}"
             for k, (z, x, y, zz) in enumerate(atoms)]
    rows.append(rule)
    return "\n".join(rows)


def route_block(*route_lines):
    rule = " " + "-" * max(len(l) for l in route_lines)
    return "\n".join([rule] + [" " + l for l in route_lines] + [rule])


def title_block(title):
    rule = " " + "-" * len(title)
    return "\n".join([rule, " " + title, rule])


def water(d_oh, theta=104.5):
    t = math.radians(theta / 2)
    return [(8, 0.0, 0.0, 0.0), (1, d_oh * math.sin(t), 0.0, d_oh * math.cos(t)),
            (1, -d_oh * math.sin(t), 0.0, d_oh * math.cos(t))]


HEADER = """ Entering Gaussian System, Link 0=g16
 Copyright (c) 1988-2019, Gaussian, Inc.  All rights reserved.
 Cite this work as:
 Gaussian 16, Revision C.01,
 ******************************************
 Gaussian 16:  ES64L-G16RevC.01  3-Jul-2019
 ******************************************
 %chk=test.chk
 %mem=1GB"""


def synthetic_irc_output():
    """Gaussian 16 style IRC: TS, two forward points (path 1), two reverse points (path 2)."""
    parts = [HEADER, route_block("#p hf/sto-3g irc=(calcfc,maxpoints=2)"),
             " (Enter l101.exe)", title_block("water irc test"),
             " Symbolic Z-matrix:", " Charge =  0 Multiplicity = 1"]
    geoms = [(0.96, -75.0), (0.97, -75.1), (0.98, -75.2), (0.95, -75.3), (0.94, -75.4)]
    labels = [None, (1, 1), (2, 1), (1, 2), (2, 2)]
    for (d, e), lab in zip(geoms, labels):
        parts.append(orientation("Input", water(d)))
        parts.append(f" SCF Done:  E(RHF) =  {e:.10f}     A.U. after    9 cycles")
        if lab:
            parts.append(f" Point Number:   {lab[0]}          Path Number:   {lab[1]}")
    parts += [" Reaction path calculation complete.",
              " Normal termination of Gaussian 16 at Mon Jan  1 00:00:00 2024."]
    return "\n".join(parts) + "\n"


def synthetic_link1_output():
    """Opt (2 steps, MP2 energies with D exponents) + --Link1-- single point."""
    parts = [HEADER,
             route_block("#p mp2/6-31g(d) opt(maxcycles=50,tight) scf=(xqc,maxconventionalcy",
                         "cles=20)"),
             title_block("water mp2"),
             " Symbolic Z-matrix:", " Charge = -1 Multiplicity = 2"]
    for step, (d, scf, mp2) in enumerate([(0.96, -75.9, "-0.76123456D+02"),
                                          (0.97, -75.95, "-0.76223456D+02")], 1):
        parts.append(orientation("Input", water(d)))
        parts.append(orientation("Standard", water(d)))  # must not double the frames
        parts.append(f" SCF Done:  E(UHF) =  {scf:.10f}     A.U. after    9 cycles")
        parts.append(f" E2 =    -0.2000000000D+00 EUMP2 =    {mp2}")
        parts.append(f" Step number   {step} out of a maximum of   50")
    parts += [" Optimization completed.", "    -- Stationary point found.",
              orientation("Input", water(0.97)),
              " Normal termination of Gaussian 16 at Mon Jan  1 00:00:00 2024.",
              " Link1:  Proceeding to internal job step number  2.",
              " %chk=test.chk",
              route_block("#P Geom=AllCheck Guess=TCheck MP2/6-31G(d) Freq"),
              title_block("water mp2"),
              " Charge = -1 Multiplicity = 2",
              orientation("Input", water(0.97)),
              " SCF Done:  E(UHF) =  -75.9500000000     A.U. after    1 cycles",
              " Normal termination of Gaussian 16 at Mon Jan  1 00:00:01 2024."]
    return "\n".join(parts) + "\n"


def synthetic_zmatrix_echo_output():
    """An output that died before any orientation table: only the echoed Z-matrix."""
    return "\n".join([
        HEADER, route_block("#p b3lyp/6-31g(d) opt"), title_block("h2o2"),
        " Symbolic Z-matrix:",
        " Charge =  0 Multiplicity = 1",
        " O",
        " O                    1    roo",
        " H                    1    roh      2    a",
        " H                    2    roh      1    a        3    d",
        "       Variables:",
        "  roo                   1.45",
        "  roh                   0.97",
        "  a                   100.",
        "  d                  -115.",
        " ",
        " Error termination via Lnk1e in l202.exe.",
    ]) + "\n"


H2O2_GJF = """%chk=h2o2.chk
%mem=100MB
#P HF/6-31G(d)
   opt

H2O2 z-matrix with a dummy atom

0 1
O1
O2 O1 roo
X3 O2 1.0 O1 90.0
H4 O1 roh O2 aooh X3 dum
H5 O2 roh O1 aooh H4 dih

Variables:
roo 1.45
roh=0.97
aooh = 100.0
dih -115.0
Constants:
dum 0.0

--Link1--
%chk=h2o2.chk
#P HF/6-31G(d) geom=allcheck guess=read freq

"""

# staggered ethane: numeric references that count a dummy atom, decorated labels
ETHANE_GJF = """# hf/sto-3g

ethane

0,1
C(Iso=13)
C(Fragment=2)  1  cc
X  2  1.0  1  90.
H  1  ch  2  ang  3  0.0  0
H  1  ch  2  ang  3  120.0
H  1  ch  2  ang  3  -120.0
H  2  ch  1  ang  3  60.0
H  2  ch  1  ang  3  180.0
H  2  ch  1  ang  3  -60.0

cc=1.53
ch=1.09
ang=110.9
"""


# ---------------------------------------------------------------- Z-matrix converter

class ZMatrixTest(unittest.TestCase):
    def check_rows(self, rows, coords):
        mol = Molecule(["C"] * len(coords), coords)
        for k, (refs, values, flag) in enumerate(rows):
            if refs is None:
                continue
            if len(refs) >= 1:
                self.assertAlmostEqual(mol.measure([k, refs[0]]), values[0], places=9)
            if len(refs) >= 2:
                self.assertAlmostEqual(mol.measure([k, refs[0], refs[1]]), values[1], places=9)
            if len(refs) == 3 and not flag:
                self.assertAlmostEqual(
                    angle_diff(mol.measure([k, refs[0], refs[1], refs[2]]), values[2]), 0.0,
                    places=8)
            if len(refs) == 3 and flag:
                self.assertAlmostEqual(mol.measure([k, refs[0], refs[2]]), values[2], places=9)

    def test_dihedral_sign_and_values(self):
        rows = [((), (), 0), ((0,), (1.2,), 0), ((1, 0), (1.3, 100.0), 0),
                ((2, 1, 0), (1.1, 110.0, 60.0), 0), ((2, 1, 0), (1.1, 110.0, -60.0), 0),
                ((3, 2, 1), (1.5, 95.0, 179.0), 0), ((0, 1, 2), (1.0, 150.0, -170.0), 0)]
        coords = zmatrix_to_cartesian(rows)
        self.check_rows(rows, coords)
        # orientation convention: atom 1 at origin, atom 2 on +z, atom 3 in the xz plane
        self.assertEqual(coords[0], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(coords[1][2], 1.2)
        self.assertAlmostEqual(coords[2][1], 0.0)

    def test_two_angle_form(self):
        rows = [((), (), 0), ((0,), (1.0,), 0), ((0, 1), (1.0, 100.0), 0),
                ((0, 1, 2), (1.1, 110.0, 115.0), 1), ((0, 1, 2), (1.1, 110.0, 115.0), -1)]
        coords = zmatrix_to_cartesian(rows)
        self.check_rows(rows, coords)
        # +1 and -1 give mirror images on either side of the plane of atoms 1, 2, 3
        self.assertNotAlmostEqual(coords[3][1], coords[4][1])
        self.assertAlmostEqual(coords[3][1], -coords[4][1])
        with self.assertRaises(ValueError):  # 10 + 20 degrees cannot span a 100 degree gap
            zmatrix_to_cartesian(rows[:3] + [((0, 1, 2), (1.0, 10.0, 20.0), 1)])

    def test_bad_references(self):
        with self.assertRaises(ValueError):
            zmatrix_to_cartesian([((), (), 0), ((1,), (1.0,), 0)])
        with self.assertRaises(ValueError):  # collinear references make the dihedral undefined
            zmatrix_to_cartesian([((), (), 0), ((0,), (1.0,), 0), ((1, 0), (1.0, 180.0), 0),
                                  ((2, 1, 0), (1.0, 90.0, 0.0), 0)])

    def test_h2o2_input_with_variables_and_dummy(self):
        doc = load("h2o2.gjf", H2O2_GJF)
        self.assertEqual(doc.format, "gaussian-inp")
        self.assertEqual(len(doc.jobs), 2)
        job = doc.jobs[0]
        self.assertEqual(job.route, "#P HF/6-31G(d) opt")
        self.assertEqual(job.title, "H2O2 z-matrix with a dummy atom")
        self.assertEqual((job.charge, job.mult), (0, 1))
        self.assertIn("%mem=100MB", job.input_lines)
        self.assertEqual(job.program, "gaussian")
        self.assertIn("allcheck", doc.jobs[1].route)
        self.assertEqual(len(doc.frames), 1)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["O", "O", "H", "H"])  # dummy X3 removed
        self.assertAlmostEqual(mol.measure([0, 1]), 1.45)
        self.assertAlmostEqual(mol.measure([0, 2]), 0.97)
        self.assertAlmostEqual(mol.measure([1, 3]), 0.97)
        self.assertAlmostEqual(mol.measure([1, 0, 2]), 100.0)
        self.assertAlmostEqual(mol.measure([0, 1, 3]), 100.0)
        self.assertAlmostEqual(mol.measure([2, 0, 1, 3]), -115.0)

    def test_ethane_numeric_refs_dummy_and_decorated_labels(self):
        doc = load("ethane.com", ETHANE_GJF)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["C", "C"] + ["H"] * 6)
        self.assertAlmostEqual(mol.measure([0, 1]), 1.53)
        for h in (2, 3, 4):
            self.assertAlmostEqual(mol.measure([0, h]), 1.09)
            self.assertAlmostEqual(mol.measure([h, 0, 1]), 110.9, places=6)
            self.assertAlmostEqual(mol.measure([h + 3, 1, 0]), 110.9, places=6)
        # staggered: every H-C-C-H dihedral is +-60 or 180
        for h1 in (2, 3, 4):
            for h2 in (5, 6, 7):
                d = abs(mol.measure([h1, 0, 1, h2]))
                self.assertTrue(min(abs(d - 60.0), abs(d - 180.0)) < 1e-6, d)

    def test_mixed_cartesian_units_and_errors(self):
        mol = molecule_from_spec(["O 0 0.0 0.0 0.0", "H 0 0.0 0.0 1.0",
                                  "H 1 r 2 a"], ["r 1.0", "a 90.0"])
        self.assertAlmostEqual(mol.measure([0, 2]), 1.0)
        self.assertAlmostEqual(mol.measure([2, 0, 1]), 90.0)
        bohr = load("h2.gjf", "#p hf/sto-3g units=au\n\nH2\n\n0 1\nH\nH 1 1.4\n\n")
        self.assertAlmostEqual(bohr.frames[0].molecule.measure([0, 1]), 1.4 * 0.529177210903)
        with self.assertRaises(ValueError):
            molecule_from_spec(["O", "H 1 r"], [])  # undefined variable
        with self.assertRaises(ValueError):
            load("bad.gjf", "#p hf\n\nbad\n\n0 1\nO\nH 1 0.9 5 104.5\n\n")

    def test_cartesian_input_with_tv_and_oniom_decorations(self):
        text = ("#p pbepbe/sto-3g\n\ncell\n\n0 1\nC-C_3  0  0.0 0.0 0.0  L\n"
                "H-H_ -1 0.0 0.0 1.09 H\nTv 3.0 0.0 0.0\nTv 0.0 3.0 0.0\nTv 0.0 0.0 3.0\n\n")
        mol = load("cell.gjf", text).frames[0].molecule
        self.assertEqual(mol.symbols, ["C", "H"])
        self.assertEqual(mol.cell, [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])


# ---------------------------------------------------------------- synthetic outputs

class SyntheticOutputTest(unittest.TestCase):
    def test_g16_irc_path_order(self):
        doc = load("irc.log", synthetic_irc_output())
        self.assertEqual(doc.format, "gaussian-out")
        self.assertEqual(doc.program, "Gaussian 16, Revision C.01")
        self.assertEqual([f.kind for f in doc.frames], ["irc"] * 5)
        # reversed path 1, TS, path 2
        self.assertEqual([round(f.energy, 1) for f in doc.frames],
                         [-75.2, -75.1, -75.0, -75.3, -75.4])
        self.assertEqual(doc.frames[2].note, "start (TS)")
        self.assertEqual([f.cycle for f in doc.frames], [1, 2, 3, 4, 5])
        job = doc.jobs[0]
        self.assertTrue(job.converged)
        self.assertEqual(job.title, "water irc test")
        self.assertEqual(job.route, "#p hf/sto-3g irc=(calcfc,maxpoints=2)")
        self.assertEqual(job.input_lines[:2], ["%chk=test.chk", "%mem=1GB"])

    def test_link1_jobs_route_wrap_and_mp2_energy(self):
        doc = load("water.out", synthetic_link1_output())
        self.assertEqual(len(doc.jobs), 2)
        opt, freq = doc.jobs
        self.assertEqual(opt.route,
                         "#p mp2/6-31g(d) opt(maxcycles=50,tight) scf=(xqc,maxconventionalcycles=20)")
        self.assertEqual((opt.charge, opt.mult), (-1, 2))
        self.assertTrue(opt.converged)
        self.assertFalse(freq.converged)
        self.assertEqual(freq.input_lines[0], "%chk=test.chk")
        self.assertEqual([(f.job, f.kind, f.cycle) for f in doc.frames],
                         [(0, "opt-cycle", 1), (0, "final", 2), (1, "geometry", None)])
        self.assertAlmostEqual(doc.frames[0].energy, -76.123456)   # EUMP2 beats SCF Done
        self.assertAlmostEqual(doc.frames[1].energy, -76.223456)
        self.assertAlmostEqual(doc.frames[2].energy, -75.95)
        self.assertEqual(doc.warnings, [])

    def test_zmatrix_echo_fallback(self):
        doc = load("h2o2.log", synthetic_zmatrix_echo_output())
        self.assertEqual(len(doc.frames), 1)
        self.assertEqual(doc.frames[0].kind, "input")
        mol = doc.frames[0].molecule
        self.assertAlmostEqual(mol.measure([0, 1]), 1.45)
        self.assertAlmostEqual(mol.measure([3, 1, 0, 2]), -115.0)
        self.assertTrue(any("error termination" in w for w in doc.warnings))


# ---------------------------------------------------------------- sample files

@unittest.skipUnless(HAVE_SAMPLES, "Chemcraft Gaussian samples not installed")
class SampleFilesTest(unittest.TestCase):
    def assertPlausible(self, doc, path):
        for f in doc.frames:
            mol = f.molecule
            self.assertGreater(len(mol), 0)
            c = mol.coords
            for i in range(len(c)):
                for j in range(i + 1, len(c)):
                    d = math.dist(c[i], c[j])
                    self.assertGreater(d, 0.5, f"{path}: atoms {i + 1},{j + 1} only {d:.3f} A apart")
            if len(mol) > 1:
                bonds = mol.bonds()
                self.assertTrue(bonds, f"{path}: no bonds found")
                for i, j in bonds:
                    self.assertLess(math.dist(c[i], c[j]), 3.5)

    def test_every_sample_loads(self):
        seen = 0
        for folder, _, files in os.walk(SAMPLES):
            for fname in files:
                if not fname.lower().endswith(GAUSSIAN_EXTENSIONS):
                    continue  # NBO side files (.31-.47) and notes are not Gaussian formats
                path = os.path.join(folder, fname)
                with self.subTest(path=path):
                    doc = load_path(path)
                    self.assertTrue(doc.format.startswith("gaussian-"), doc.format)
                    for job in doc.jobs:
                        self.assertEqual(job.program, "gaussian")
                    self.assertPlausible(doc, path)
                    seen += 1
        self.assertEqual(seen, 29)

    def load(self, *parts, fmt="gaussian-out"):
        doc = load_path(sample(*parts))
        self.assertEqual(doc.format, fmt)
        return doc

    def test_opt_freq_g09(self):
        doc = self.load("Optimization and frequencies", "c6h6ch3.out")
        self.assertEqual(doc.program, "Gaussian 09, Revision D.01")
        self.assertEqual(len(doc.jobs), 2)
        self.assertEqual(doc.jobs[0].route, "#P RB3LYP/6-311G(d,p) OPT FREQ")
        self.assertEqual(doc.jobs[0].title, "Toluene")
        self.assertTrue(doc.jobs[0].converged)
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle"] * 6 + ["final", "geometry"])
        self.assertEqual(len(doc.frames[0].molecule), 15)
        self.assertAlmostEqual(doc.frames[0].energy, -271.636047231)
        self.assertAlmostEqual(doc.frames[-2].energy, -271.636052634)
        self.assertAlmostEqual(doc.frames[-1].molecule.measure([9, 11]), 1.5103, places=3)

    def test_wrapped_route_g09(self):
        doc = self.load("Solvation", "PCM_SPHERES_G09D", "pcm.log")
        self.assertEqual(doc.jobs[0].route,
                         "#P PBE1PBE/Gen EmpiricalDispersion=GD3 Opt=(CalcAll,Tight) "
                         "Int=Ultrafine Freq=(NoRaman) SCRF=(PCM,Solvent=Water,Read) "
                         "Temperature=310.15")
        self.assertEqual(doc.jobs[0].title, "NHC2 PBE0 tzvp PCM geom opt tight")
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (1, 1))
        self.assertIn("%chk=NHC2_H+_pbe0_tzvp_aq_opt.chk", doc.jobs[0].input_lines)
        self.assertEqual(len(doc.frames), 8)
        self.assertAlmostEqual(doc.frames[6].energy, -305.059343877)

    def test_irc_g03_four_links(self):
        doc = self.load("IRC", "IRC.out")
        self.assertEqual(doc.program, "Gaussian 03, Revision B.03")
        self.assertEqual([_kind(j) for j in doc.jobs], ["freq", "opt", "freq", "irc"])
        self.assertTrue(doc.jobs[1].converged and doc.jobs[3].converged)
        irc = [f for f in doc.frames if f.kind == "irc"]
        self.assertEqual(len(irc), 21)
        # matches "Summary of reaction path following" (energies along the path)
        self.assertAlmostEqual(irc[0].energy, 0.13762, places=5)
        self.assertAlmostEqual(irc[10].energy, 0.15556, places=5)
        self.assertEqual(irc[10].note, "start (TS)")
        self.assertAlmostEqual(irc[-1].energy, 0.08828, places=5)
        self.assertAlmostEqual(irc[0].molecule.coords[0][1], 0.29296, places=4)
        opt = [f for f in doc.frames if f.job == 1]
        self.assertEqual(len(opt), 38)
        self.assertEqual(opt[-1].kind, "final")
        self.assertAlmostEqual(opt[-1].energy, 0.155558243756)  # semi-empirical "Energy="

    def test_relaxed_scan(self):
        doc = self.load("PES scan", "H2O_PES_MODRED.out")
        self.assertEqual([f.kind for f in doc.frames], ["scan"] * 21)
        self.assertEqual([f.cycle for f in doc.frames], list(range(1, 22)))
        for k, f in enumerate(doc.frames):
            self.assertAlmostEqual(f.molecule.measure([1, 0, 2]), 120.0 - 2 * k, places=2)
        # "Summary of Optimized Potential Surface Scan"
        self.assertAlmostEqual(doc.frames[0].energy, -76.44183, places=5)
        self.assertAlmostEqual(doc.frames[0].molecule.measure([0, 1]), 0.95421, places=4)
        self.assertAlmostEqual(doc.frames[-1].energy, -76.43207, places=5)
        self.assertTrue(doc.jobs[0].converged)

    def test_bomd_trajectory(self):
        doc = self.load("BOMD", "traj_001a.com.log")
        self.assertEqual(len(doc.frames), 541)
        self.assertTrue(all(f.kind == "md" for f in doc.frames))
        self.assertEqual(len(doc.frames[0].molecule), 32)
        self.assertIn("Al", doc.frames[0].molecule.symbols)
        self.assertAlmostEqual(doc.frames[0].energy, -3282.12955244)
        self.assertAlmostEqual(doc.frames[1].energy, -3282.12625258)

    def test_oniom_standard_orientation_only(self):
        doc = self.load("ONIOM", "oniom.out")
        self.assertEqual(len(doc.frames), 21)
        self.assertEqual(len(doc.frames[0].molecule), 92)
        self.assertAlmostEqual(doc.frames[0].energy, -422.541358746669)  # ONIOM extrapolated
        self.assertAlmostEqual(doc.frames[1].energy, -425.451917692072)
        self.assertIsNone(doc.frames[-1].energy)  # output truncated before that energy
        self.assertTrue(doc.warnings)

    def test_g98_and_old_formats(self):
        doc = self.load("NO", "C2H2.out")
        self.assertEqual(doc.program, "Gaussian 98, Revision A.3")
        self.assertAlmostEqual(doc.frames[0].molecule.measure([0, 1]), 1.18548, places=5)
        self.assertAlmostEqual(doc.frames[0].energy, -76.8178245342)
        doc = self.load("Solvation", "NAFT_SOLV_PCM.out")
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (-1, 2))
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle"] * 3 + ["final"])
        self.assertAlmostEqual(doc.frames[-1].energy, -845.565142901)
        self.assertIn("Cl", doc.frames[-1].molecule.symbols)

    def test_excited_state_energies(self):
        doc = self.load("TDDFT_fluorescence",
                        "9_ACA_DFT_PBE1PBE_6311++Gdp_Acetone_td_opt.out")
        self.assertEqual(len(doc.frames), 14)
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertAlmostEqual(doc.frames[0].energy, -727.333240552)  # E(TD-HF/TD-KS)
        doc = self.load("CIS", "Benzene_CIS.out")
        self.assertAlmostEqual(doc.frames[0].energy, -230.482235608)  # E(CIS)

    def test_periodic_cell(self):
        doc = self.load("PBC", "crystal.out")
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["Ga"] * 4 + ["As"] * 4)
        self.assertEqual(mol.cell, [[5.65, 0.0, 0.0], [0.0, 5.65, 0.0], [0.0, 0.0, 5.65]])
        self.assertAlmostEqual(mol.measure([0, 4]), 2.44652, places=4)

    def test_freqchk_output_without_banner(self):
        doc = self.load("freqchk", "freqchk.out")
        self.assertEqual(len(doc.frames[0].molecule), 54)
        self.assertEqual(doc.frames[0].molecule.symbols[0], "Fe")
        self.assertAlmostEqual(doc.frames[0].molecule.measure([0, 1]), 2.12285, places=4)

    def test_nmr_two_links_and_misc(self):
        doc = self.load("NMR", "TMS.out")
        self.assertEqual(len(doc.jobs), 2)
        self.assertEqual(doc.jobs[1].route, "#P RB3LYP/6-311G(d,p) GUESS(READ) GEOM(ALLCHECK) NMR")
        self.assertEqual(doc.frames[-1].job, 1)
        self.assertAlmostEqual(doc.frames[-1].molecule.measure([0, 1]), 1.8914, places=3)
        doc = self.load("TDDFT", "copor_TDDFT.out")
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 2))
        self.assertEqual(doc.frames[0].molecule.symbols[0], "Co")
        doc = self.load("Anharmonic frequencies", "ANI_D01_anharm2.out")
        self.assertEqual([f.kind for f in doc.frames], ["final", "geometry"])
        doc = self.load("NBO", "B3LYP_DGDZVP", "H2O-dgdzvp-nbo.out")
        self.assertAlmostEqual(doc.frames[0].energy, -76.4357494977)

    def test_fchk(self):
        doc = self.load("fchk", "ch4.fch", fmt="gaussian-fchk")
        self.assertEqual(doc.frames[0].molecule.symbols, ["C", "H", "H", "H", "H"])
        self.assertAlmostEqual(doc.frames[0].energy, -40.19490631335482)
        self.assertAlmostEqual(doc.frames[0].molecule.measure([0, 1]), 1.0935, places=3)
        self.assertEqual(doc.jobs[0].title, "CH4")
        self.assertEqual(doc.jobs[0].route, "#P RHF/6-31G(d)")
        doc = self.load("Optimization and frequencies", "c6h6ch3.fch", fmt="gaussian-fchk")
        self.assertEqual(len(doc.frames), 1)  # single "Opt point" equals the current geometry
        self.assertEqual(doc.jobs[0].route, "#P RB3LYP/6-311G(d,p) Freq")
        self.assertAlmostEqual(doc.frames[0].energy, -271.6360526335183)
        self.assertAlmostEqual(doc.frames[0].molecule.measure([9, 11]), 1.5103, places=3)
        doc = self.load("fchk", "GTEST_Hessian.fch", fmt="gaussian-fchk")
        self.assertEqual(len(doc.frames[0].molecule), 9)

    def test_inputs(self):
        doc = self.load("IRC", "IRC.gjf", fmt="gaussian-inp")
        self.assertEqual(len(doc.jobs), 4)
        self.assertEqual(doc.jobs[1].route,
                         "#P PM3 guess=read geom=allcheck nosymm opt(gdiis, maxcycle=100,ts,noeigen)")
        self.assertEqual(len(doc.frames), 1)
        self.assertAlmostEqual(doc.frames[0].molecule.measure([0, 1]), 1.385591)
        doc = self.load("ONIOM", "oniom.gjf", fmt="gaussian-inp")
        self.assertEqual(len(doc.frames[0].molecule), 92)
        self.assertEqual(doc.jobs[0].title, "Title Card Required")
        doc = self.load("NO", "C2H2.gjf", fmt="gaussian-inp")
        self.assertEqual(doc.jobs[0].input_lines[0], "%chk=c2h2")
        self.assertAlmostEqual(doc.frames[0].molecule.measure([0, 1]), 1.18548)
        doc = self.load("PES scan", "H2O_PES_MODRED.gjf", fmt="gaussian-inp")
        self.assertEqual(doc.jobs[0].route,
                         "#P RB3LYP/6-311G(d,p) SCF(TIGHT) gfinput POP(NBO, MK) OPT(MODREDUNDANT)")
        self.assertEqual(doc.frames[0].molecule.symbols, ["O", "H", "H"])
        doc = self.load("Solvation", "NAFT_SOLV_PCM.gjf", fmt="gaussian-inp")
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (-1, 2))


def _kind(job):
    return job.name.split("(", 1)[1].rstrip(")")


@unittest.skipUnless(os.path.isfile(ORCA_SAMPLE), "Chemcraft ORCA sample not installed")
class DetectionTest(unittest.TestCase):
    def test_orca_output_not_stolen(self):
        self.assertEqual(load_path(ORCA_SAMPLE).format, "orca-out")


class DetectionTextTest(unittest.TestCase):
    def test_input_detected_without_extension(self):
        self.assertEqual(load("h2o2.txt", H2O2_GJF).format, "gaussian-inp")

    def test_output_detected_without_extension(self):
        self.assertEqual(load("irc.txt", synthetic_irc_output()).format, "gaussian-out")


if __name__ == "__main__":
    unittest.main()
