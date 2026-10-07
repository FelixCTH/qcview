"""Readers for Molpro, Turbomole, Dalton, CFOUR, Jaguar, ADF, MOLCAS, xtb, MOPAC, Spartan and
Priroda.

Sample-file tests use the third-party Chemcraft samples (C:\\Chemcraft\\samples) by absolute
path and are skipped when they are absent; nothing is copied into the repository. MOPAC has
no sample: its tests use small hand-written synthetic snippets (marked below).
"""

import itertools
import math
import os
import unittest

from qcview.formats import load, load_path

SAMPLES = r"C:\Chemcraft\samples"


def sample(*parts):
    path = os.path.join(SAMPLES, *parts)
    if not os.path.exists(path):
        raise unittest.SkipTest(f"sample file not available: {path}")
    return path


def dist(mol, i, j):
    return math.dist(mol.coords[i], mol.coords[j])


class SampleCase(unittest.TestCase):
    def check_sane(self, doc):
        """No two atoms closer than 0.5 A in any frame; every frame has a job."""
        for f in doc.frames:
            self.assertLess(f.job, len(doc.jobs))
            for a, b in itertools.combinations(f.molecule.coords, 2):
                self.assertGreater(math.dist(a, b), 0.5, f"atoms too close in {doc.name}")

    def load(self, *parts, fmt=None, atoms=None):
        doc = load_path(sample(*parts))
        if fmt:
            self.assertEqual(doc.format, fmt)
        if atoms is not None:
            for f in doc.frames:
                self.assertEqual(len(f.molecule), atoms)
        self.check_sane(doc)
        return doc


class TestMolpro(SampleCase):
    def test_opt_freq_out(self):
        doc = self.load("Molpro", "Optimization and frequencies", "form_optfreq.out", fmt="molpro", atoms=4)
        self.assertEqual(doc.program, "Molpro 2008.1")
        # HF optimisation (converged at point 1), then the MP2 optimisation (4 points)
        self.assertEqual([f.kind for f in doc.frames],
                         ["opt-cycle", "final", "opt-cycle", "opt-cycle", "opt-cycle", "opt-cycle", "final"])
        self.assertEqual([f.cycle for f in doc.frames[2:6]], [1, 2, 3, 4])
        last = doc.frames[-1]
        self.assertAlmostEqual(last.energy, -114.19323455, places=8)
        self.assertAlmostEqual(dist(last.molecule, 0, 1), 0.6867943680 + 0.5290714233, places=4)  # C=O
        self.assertAlmostEqual(doc.frames[1].energy, -113.87722272, places=8)  # HF optimum
        self.assertAlmostEqual(doc.frames[2].energy, -114.19097626, places=8)  # MP2 start
        job = doc.jobs[0]
        self.assertTrue(job.converged)
        self.assertEqual((job.charge, job.mult), (0, 1))
        self.assertEqual(job.title, "formaldehyde frequencies")

    def test_log_file(self):
        doc = self.load("Molpro", "Optimization and frequencies", "form_optfreq.log", fmt="molpro", atoms=4)
        # numerical-Hessian displacement geometries are not listed
        self.assertLessEqual(len(doc.frames), 6)
        self.assertAlmostEqual(doc.frames[-1].energy, -114.1932345, places=6)

    def test_bsse(self):
        doc = self.load("Molpro", "BSSE", "laf3_bsse.out", fmt="molpro", atoms=4)
        self.assertAlmostEqual(doc.frames[0].energy, -734.775211371490, places=8)
        self.assertAlmostEqual(dist(doc.frames[0].molecule, 0, 3), 2.120967, places=4)  # La-F
        self.assertEqual(doc.frames[0].molecule.symbols[3], "La")
        la = self.load("Molpro", "BSSE", "la_bsse.out", fmt="molpro")
        self.assertEqual(la.jobs[0].charge, 3)  # La3+ with ghost F atoms (ECP charge 29, 26 e)

    def test_input(self):
        doc = self.load("Molpro", "Optimization and frequencies", "form_optfreq.inp", fmt="molpro-inp", atoms=4)
        self.assertAlmostEqual(dist(doc.frames[0].molecule, 0, 1), 1.1820651491, places=6)


class TestTurbomole(SampleCase):
    def test_ridft(self):
        doc = self.load("Turbomole", "ridft.out", fmt="turbomole", atoms=3)
        self.assertEqual(doc.program, "TURBOMOLE V6.0")
        f = doc.frames[0]
        self.assertAlmostEqual(f.energy, -76.34478194037, places=10)
        self.assertAlmostEqual(dist(f.molecule, 0, 1), 0.96533, places=4)  # bohr -> A
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 1))

    def test_aoforce(self):
        doc = self.load("Turbomole", "aoforce.out", fmt="turbomole", atoms=3)
        self.assertEqual(doc.frames[0].molecule.symbols, ["O", "H", "H"])

    def test_convergence_xyz_is_xyz(self):
        doc = self.load("TurbomoleMultXYZ", "convergence.xyz", fmt="xyz", atoms=88)
        self.assertGreater(len(doc.frames), 100)
        self.assertAlmostEqual(doc.frames[0].energy, -16559.7789373, places=6)

    def test_coord_file_without_extension(self):
        text = ("$coord\n"
                "    2.12560243    0.00000000    0.72305259      o\n"
                "    2.12560243    1.43493886    1.84941054      h\n"
                "    2.12560243   -1.43493886    1.84941054      h f\n"
                "$user-defined bonds\n$end\n")
        doc = load("coord", text)
        self.assertEqual(doc.format, "turbomole-coord")
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["O", "H", "H"])
        self.assertAlmostEqual(dist(mol, 0, 1), 0.96533, places=4)

    def test_gradient_file(self):
        text = ("$grad          cartesian gradients\n"
                "  cycle =      1    SCF energy =      -76.3447819404   |dE/xyz| =  0.012345\n"
                "    2.12560243    0.00000000    0.72305259      o\n"
                "    2.12560243    1.43493886    1.84941054      h\n"
                "  0.1000000D-01  0.0000000D+00  0.2000000D-02\n"
                "  0.1000000D-01  0.0000000D+00  0.2000000D-02\n"
                "  cycle =      2    SCF energy =      -76.3457819404   |dE/xyz| =  0.002345\n"
                "    2.12560243    0.00000000    0.73305259      o\n"
                "    2.12560243    1.43493886    1.84941054      h\n"
                "  0.1000000D-01  0.0000000D+00  0.2000000D-02\n"
                "  0.1000000D-01  0.0000000D+00  0.2000000D-02\n"
                "$end\n")
        doc = load("gradient", text)
        self.assertEqual(doc.format, "turbomole-grad")
        self.assertEqual([(f.cycle, f.energy) for f in doc.frames], [(1, -76.3447819404), (2, -76.3457819404)])


class TestDalton(SampleCase):
    def test_opt_zmatrix_job(self):
        doc = self.load("Dalton", "Optimization and frequencies", "c6h3f3.out", fmt="dalton", atoms=12)
        self.assertEqual(doc.program, "Dalton 2.0 rev. 0")
        self.assertEqual(len(doc.frames), 1)
        self.assertEqual(doc.frames[0].kind, "final")
        self.assertAlmostEqual(doc.frames[0].energy, -520.270521561010, places=8)
        self.assertTrue(doc.jobs[0].converged)

    def test_saddle(self):
        doc = self.load("Dalton", "Saddle point", "c2h6.out", fmt="dalton", atoms=8)
        self.assertEqual(len(doc.frames), 7)
        self.assertEqual([f.cycle for f in doc.frames[:6]], [1, 2, 3, 4, 5, 6])
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertAlmostEqual(doc.frames[1].energy, -78.303799872735, places=9)
        self.assertAlmostEqual(doc.frames[-1].energy, -78.301605392187, places=8)

    def test_walk_drops_cavity_center(self):
        doc = self.load("Dalton", "Solvation", "solv.out", fmt="dalton", atoms=5)
        self.assertNotIn("Ca", doc.frames[-1].molecule.symbols)
        self.assertEqual(doc.frames[-1].kind, "final")

    def test_dalton2016(self):
        doc = self.load("Dalton", "NMR_NEW", "NMR_TMS_SVP.out", fmt="dalton", atoms=17)
        self.assertEqual(doc.program, "Dalton 2016.0")
        self.assertAlmostEqual(doc.frames[0].energy, -448.6568644188, places=9)
        self.assertAlmostEqual(dist(doc.frames[0].molecule, 0, 1), 3.562947 * 0.529177210903, places=4)

    def test_mol_inputs(self):
        z = self.load("Dalton", "Optimization and frequencies", "c6h3f3.mol", fmt="dalton-mol", atoms=12)
        self.assertAlmostEqual(dist(z.frames[0].molecule, 0, 1), 1.392733, places=5)
        self.assertAlmostEqual(dist(z.frames[0].molecule, 0, 6), 1.080187, places=5)
        c = self.load("Dalton", "Saddle point", "c2h6.mol", fmt="dalton-mol", atoms=8)
        self.assertAlmostEqual(dist(c.frames[0].molecule, 0, 1), 2 * 1.4597876282 * 0.529177210903, places=6)
        self.load("Dalton", "Solvation", "solv.mol", fmt="dalton-mol", atoms=5)

    def test_mol_symmetry_generators(self):
        text = ("BASIS\ncc-pVDZ\nwater\n\nAtomtypes=2 Generators=2 X Y Angstrom\n"
                "Charge=8.0 Atoms=1\nO 0.0 0.0 0.0\nCharge=1.0 Atoms=1\nH 0.757 0.0 0.586\n")
        doc = load("w.mol", text)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["O", "H", "H"])
        self.assertAlmostEqual(dist(mol, 1, 2), 1.514, places=6)


class TestCfour(SampleCase):
    def test_optimization(self):
        doc = self.load("CFOUR", "OPTIMIZATION_OUTPUT.out", fmt="cfour", atoms=8)
        self.assertEqual(doc.program, "CFOUR 1.2")
        self.assertEqual(len(doc.frames), 5)
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertAlmostEqual(doc.frames[0].energy, -191.654420137827, places=9)  # CCSD(T)
        self.assertAlmostEqual(doc.frames[-1].energy, -191.654947104354, places=9)
        self.assertAlmostEqual(dist(doc.frames[-1].molecule, 0, 1), 1.33585, places=4)
        job = doc.jobs[0]
        self.assertEqual((job.charge, job.mult, job.converged), (0, 1, True))
        self.assertIn("CCSD(T)", job.route)

    def test_dummy_atoms_dropped(self):
        doc = self.load("CFOUR", "cfour-O3-pcvtz-FREQ.out", fmt="cfour", atoms=3)
        self.assertEqual(doc.frames[0].molecule.symbols, ["O", "O", "O"])

    def test_log_and_freq(self):
        doc = self.load("CFOUR", "cfour-ONNO2--AUG-pvtz.log", fmt="cfour", atoms=5)
        self.assertEqual(len(doc.frames), 10)
        self.assertTrue(doc.jobs[0].converged)
        self.load("CFOUR", "FREQUENCY_OUTPUT.out", fmt="cfour", atoms=8)


class TestJaguar(SampleCase):
    def test_output(self):
        doc = self.load("Jaguar", "Water_min_freq.out", fmt="jaguar-out", atoms=3)
        self.assertEqual(doc.program, "Jaguar 6.5 (release 106)")
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertAlmostEqual(doc.frames[-1].energy, -76.40700238, places=7)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult, doc.jobs[0].converged), (0, 1, True))

    def test_input(self):
        doc = self.load("Jaguar", "Water_min_freq.in", fmt="jaguar-in", atoms=3)
        mol = doc.frames[0].molecule
        self.assertAlmostEqual(mol.coords[0][0], -0.0663870321)
        self.assertEqual(doc.jobs[0].charge, 0)


class TestADF(SampleCase):
    def test_c2h4(self):
        doc = self.load("ADF", "C2H4-sym.out", fmt="adf", atoms=6)
        self.assertEqual(doc.program, "ADF 2005.01")
        self.assertEqual(len(doc.jobs), 1)  # atomic "Create" runs have no geometry
        self.assertAlmostEqual(doc.frames[0].energy, -1.227959599309412, places=12)
        self.assertAlmostEqual(dist(doc.frames[0].molecule, 0, 1), 1.3326, places=4)

    def test_ge2_cation(self):
        doc = self.load("ADF", "Ge2.out", fmt="adf", atoms=2)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (1, 4))
        self.assertEqual(doc.jobs[0].name, "Ge2+, scf")


class TestMolcas(SampleCase):
    def test_opt(self):
        doc = self.load("Molcas", "H2O_nosymm.log", fmt="molcas", atoms=3)
        self.assertEqual(doc.program, "MOLCAS 8.1")
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle"] * 4 + ["final"])
        self.assertAlmostEqual(doc.frames[0].energy, -76.0098616128, places=9)
        self.assertAlmostEqual(doc.frames[-1].energy, -76.0107465080, places=9)
        self.assertTrue(doc.jobs[0].converged)

    def test_old_version_loop(self):
        doc = self.load("Molcas", "groundstate_opt.log", fmt="molcas", atoms=19)
        self.assertEqual(len(doc.frames), 9)  # 8 SLAPAF iterations + final structure
        self.assertAlmostEqual(doc.frames[7].energy, -454.45699656, places=8)

    def test_scan_jobs_and_ts(self):
        doc = self.load("Molcas", "H2O-PES-Relax.out", fmt="molcas", atoms=3)
        self.assertEqual(len(doc.jobs), 3)
        self.assertTrue(all(j.converged for j in doc.jobs))
        ts = self.load("Molcas", "TS.out", fmt="molcas", atoms=3)
        self.assertTrue(ts.jobs[0].converged)

    def test_sp_and_inputs(self):
        doc = self.load("Molcas", "excitedstate_sp.log", fmt="molcas", atoms=19)
        self.assertAlmostEqual(doc.frames[0].energy, -455.85888329, places=8)  # MS-CASPT2 root 1
        self.load("Molcas", "H2O-PES-Relax.inp", fmt="molcas-inp", atoms=3)
        self.load("Molcas", "groundstate_opt_input.rinp", fmt="molcas-inp", atoms=19)


class TestXtb(SampleCase):
    def test_xtbopt_log_frames(self):
        doc = self.load("xtb", "xtbopt.log", atoms=3)
        self.assertEqual(doc.format, "xtb-trj")
        self.assertEqual(len(doc.frames), 4)
        self.assertEqual(doc.frames[-1].kind, "opt-cycle")
        self.assertAlmostEqual(doc.frames[-1].energy, -5.070544415190, places=10)

    def test_g98_file_loads(self):
        doc = self.load("xtb", "g98.xtb", atoms=4)
        self.assertEqual(doc.frames[0].molecule.symbols, ["H", "C", "C", "H"])

    # trimmed from a real `xtb mol.xyz --opt` run (xtb 6.7.1pre)
    XTB_OUT = """\
      -----------------------------------------------------------
     |                   =====================                   |
     |                           x T B                           |
     |                   =====================                   |
      -----------------------------------------------------------

   * xtb version 6.7.1pre (5071a88) compiled by 'Marcel@Raven' on 2024-07-23

          :  Hamiltonian                  GFN2-xTB          :
          :  net charge                          0          :
          :  unpaired electrons                  0          :

   *** GEOMETRY OPTIMIZATION CONVERGED AFTER 4 ITERATIONS ***

final structure:
================
3
 xtb: 6.7.1pre (5071a88)
O            0.00799879004945        0.01017741312468       -0.00000000000000
H            0.96618902308241       -0.01303105338259        0.00000000000000
H           -0.25418781313185        0.93285364025791        0.00000000000000

         :: total energy              -5.070543980551 Eh    ::
           -------------------------------------------------
          | TOTAL ENERGY               -5.070543980551 Eh   |
           -------------------------------------------------
"""

    def test_stdout(self):
        doc = load("opt.out", self.XTB_OUT)
        self.assertEqual(doc.format, "xtb")
        self.assertEqual(doc.program, "xtb 6.7.1pre")
        f = doc.frames[0]
        self.assertEqual(f.kind, "final")
        self.assertAlmostEqual(f.energy, -5.070543980551)
        self.assertAlmostEqual(dist(f.molecule, 0, 1), 0.95847, places=4)
        job = doc.jobs[0]
        self.assertEqual((job.charge, job.mult, job.converged, job.route), (0, 1, True, "GFN2-xTB"))


class TestSpartan(SampleCase):
    def test_output(self):
        doc = self.load("Spartan", "voutput.out", fmt="spartan", atoms=4)
        self.assertEqual(len(doc.jobs), 4)
        self.assertEqual([f.kind for f in doc.frames[:3]], ["opt-cycle", "opt-cycle", "final"])
        self.assertAlmostEqual(doc.frames[2].energy, -114.500473770, places=9)
        self.assertAlmostEqual(dist(doc.frames[2].molecule, 0, 3), 1.206535, places=5)
        self.assertTrue(doc.jobs[0].converged)
        self.assertEqual(doc.jobs[0].route, "OPT B3LYP 6-31G(d)")


class TestPriroda(SampleCase):
    def test_opt(self):
        doc = self.load("Priroda", "pdcl4.out", fmt="priroda", atoms=5)
        self.assertEqual(doc.program, "Priroda 1.18 (26.06.2001)")
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle", "opt-cycle", "final"])
        self.assertAlmostEqual(doc.frames[0].energy, -6780.150294800, places=6)
        self.assertAlmostEqual(dist(doc.frames[0].molecule, 0, 1), 2.4, places=4)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (-2, 1))

    def test_priroda16(self):
        doc = self.load("Priroda", "corannulene.PBE.L22.NMR.out", fmt="priroda", atoms=30)
        self.assertAlmostEqual(doc.frames[0].energy, -767.3788268025, places=8)


# ------------------------------------------------------------------ MOPAC (synthetic)

# SYNTHETIC: hand-written in the layout of a MOPAC2016 output (no real sample available)
MOPAC_OUT = """\
 *******************************************************************************
 ** Cite this program as: MOPAC2016, Version: 22.0.6W, James J. P. Stewart,   **
 **                                                                           **
 **                                MOPAC2016                                  **
 **                                                                           **
 *******************************************************************************

                                PM7 CALCULATION RESULTS

 *******************************************************************************
 *  CALCULATION DONE:                                       Mon Jan  1 00:00:00 2024 *
 *  PRECISE    - CRITERIA TO BE INCREASED BY 100 TIMES
 *  CHARGE ON SYSTEM = +1
 *******************************************************************************
 PM7 PRECISE CHARGE=1 DOUBLET
 water radical cation


                             CARTESIAN COORDINATES

   1    O          0.000000000     0.000000000     0.000000000
   2    H          0.980000000     0.000000000     0.000000000
   3    H         -0.245000000     0.948800000     0.000000000

 CYCLE:     1 TIME:   0.003 TIME LEFT:  2.00D  GRAD.:    16.874 HEAT:  230.12
     GRADIENT =  0.01234 IS LESS THAN CUTOFF =  1.00000


          FINAL HEAT OF FORMATION =        229.81234 KCAL/MOL =     961.53483 KJ/MOL

          TOTAL ENERGY            =       -305.50000 EV
          ELECTRONIC ENERGY       =       -471.20000 EV

                             CARTESIAN COORDINATES

   1    O          0.000000000     0.000000000     0.000000000
   2    H          1.000000000     0.000000000     0.000000000
   3    H         -0.250000000     0.968245837     0.000000000

"""

# SYNTHETIC: MOPAC archive tail with an internal-coordinate geometry
MOPAC_ARC = """\
 ARCHIVE FILE FOR:  water

          FINAL HEAT OF FORMATION =        -57.76345 KCAL/MOL
          TOTAL ENERGY            =       -322.33829 EV

      FINAL GEOMETRY OBTAINED
 PM7 PRECISE
 water

  O     0.00000000  0    0.0000000  0    0.0000000  0     0    0    0
  H     0.96000000 +1    0.0000000  0    0.0000000  0     1    0    0
  H     0.96000000 +1  104.5000000 +1    0.0000000  0     1    2    0
"""

# SYNTHETIC: MOPAC input with Cartesian coordinates and optimisation flags
MOPAC_MOP = """\
PM6 CHARGE=0 SINGLET
formaldehyde

C     0.000000 1   0.000000 1   0.000000 1
O     1.210000 1   0.000000 1   0.000000 1
H    -0.550000 1   0.940000 1   0.000000 1
H    -0.550000 1  -0.940000 1   0.000000 1
"""


class TestMopac(unittest.TestCase):
    def test_output(self):
        doc = load("job.out", MOPAC_OUT)
        self.assertEqual(doc.format, "mopac-out")
        self.assertTrue(doc.program.startswith("MOPAC2016"))
        self.assertEqual([f.kind for f in doc.frames], ["input", "final"])
        final = doc.frames[-1]
        self.assertAlmostEqual(final.energy, -305.5 / 27.211386245988, places=8)
        self.assertIn("229.812", final.note)
        self.assertAlmostEqual(dist(final.molecule, 0, 1), 1.0)
        job = doc.jobs[0]
        self.assertEqual((job.charge, job.mult, job.converged), (1, 2, True))
        self.assertEqual(job.route, "PM7 PRECISE CHARGE=1 DOUBLET")

    def test_archive_internal_coordinates(self):
        doc = load("water.arc", MOPAC_ARC)
        self.assertEqual(doc.format, "mopac-arc")
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["O", "H", "H"])
        self.assertAlmostEqual(dist(mol, 0, 1), 0.96)
        self.assertAlmostEqual(dist(mol, 0, 2), 0.96)
        self.assertAlmostEqual(dist(mol, 1, 2), 2 * 0.96 * math.sin(math.radians(104.5 / 2)))
        self.assertAlmostEqual(doc.frames[0].energy, -322.33829 / 27.211386245988, places=8)

    def test_input(self):
        doc = load("h2co.mop", MOPAC_MOP)
        self.assertEqual(doc.format, "mopac-inp")
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["C", "O", "H", "H"])
        self.assertAlmostEqual(dist(mol, 0, 1), 1.21)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 1))


class TestDetection(SampleCase):
    def test_orca_still_orca(self):
        doc = load_path(sample("ORCA", "Hess", "carb.out"))
        self.assertEqual(doc.format, "orca-out")

    def test_sample_detection(self):
        expected = {
            ("Molpro", "BSSE", "f_bsse.out"): "molpro",
            ("Turbomole", "ridft.out"): "turbomole",
            ("Dalton", "Saddle point", "c2h6.out"): "dalton",
            ("CFOUR", "FREQUENCY_OUTPUT.out"): "cfour",
            ("ADF", "Ge2.out"): "adf",
            ("Molcas", "TS.out"): "molcas",
            ("Spartan", "voutput.out"): "spartan",
            ("Priroda", "pdcl4.out"): "priroda",
        }
        for parts, fmt in expected.items():
            path = os.path.join(SAMPLES, *parts)
            if os.path.exists(path):
                self.assertEqual(load_path(path).format, fmt, path)


if __name__ == "__main__":
    unittest.main()
