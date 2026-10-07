"""Readers for GAMESS-US/Firefly, GAMESS-UK, NWChem, Q-Chem and Psi4.

Sample-file tests use the Chemcraft sample collection when it is installed and are skipped
otherwise; the synthetic tests always run.
"""

import itertools
import os
import unittest

from qcview.formats import load, load_path
from qcview.formats.gamess import expand_symmetry, parse_point_group, point_group_ops
from qcview.formats.qchem import zmatrix_to_cartesian
from qcview.geometry import angle, distance

SAMPLES = r"C:\Chemcraft\samples"
FOLDERS = ["GamessUS", "Firefly", "GamessUK", "NWChem", "QChem", "PSI"]
NO_GEOMETRY = {"comment.txt"}            # plain notes shipped with the samples
EXPECTED_ERRORS = {"ch4.nw"}             # geometry loaded from an external .xyz file


def sample(*parts):
    path = os.path.join(SAMPLES, *parts)
    if not os.path.exists(path):
        raise unittest.SkipTest(f"sample file not available: {path}")
    return path


def bond(frame, i, j):
    return distance(frame.molecule.coords[i], frame.molecule.coords[j])


class SampleCase(unittest.TestCase):
    def load(self, *parts, fmt=None, atoms=None):
        doc = load_path(sample(*parts))
        if fmt:
            self.assertEqual(doc.format, fmt)
        if atoms is not None:
            for f in doc.frames:
                self.assertEqual(len(f.molecule), atoms)
        return doc


class TestGamessUS(SampleCase):
    def test_optimisation(self):
        doc = self.load("GamessUS", "Optimization and frequencies", "ch4_opthess.out",
                        fmt="gamess-out", atoms=5)
        self.assertEqual(doc.program, "GAMESS (US) 22 FEB 2006 (R2)")
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle", "opt-cycle", "final"])
        self.assertEqual([f.cycle for f in doc.frames], [1, 2, 3])
        self.assertAlmostEqual(doc.frames[0].energy, -40.2031602874, places=9)
        self.assertAlmostEqual(doc.frames[-1].energy, -40.2033516372, places=9)
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1), 1.0918796, places=5)
        self.assertAlmostEqual(bond(doc.frames[-1], 0, 1), 1.0834824, places=5)
        job = doc.jobs[0]
        self.assertTrue(job.converged)
        self.assertEqual((job.charge, job.mult, job.program), (0, 1, "gamess"))
        self.assertIn("runtyp=optimize", job.route)
        self.assertEqual(job.title, "CH4")
        self.assertTrue(job.input_lines)

    def test_td_input_is_expanded(self):
        doc = self.load("GamessUS", "Optimization and frequencies", "ch4_opthess.inp",
                        fmt="gamess-inp", atoms=5)
        f = doc.frames[0]
        self.assertEqual(f.kind, "input")
        self.assertEqual(f.molecule.symbols, ["C", "H", "H", "H", "H"])
        for k in range(1, 5):
            self.assertAlmostEqual(bond(f, 0, k), 1.0918796, places=5)

    def test_cartesian_td_input(self):
        doc = self.load("GamessUS", "NMR", "TMS.INP", fmt="gamess-inp", atoms=17)
        out = self.load("GamessUS", "NMR", "TMS.out", fmt="gamess-out", atoms=17)
        self.assertAlmostEqual(out.frames[0].energy, -442.275389959, places=8)
        self.assertEqual(sorted(doc.frames[0].molecule.symbols),
                         sorted(out.frames[0].molecule.symbols))

    def test_inline_basis_and_partial_coordinates(self):
        inp = self.load("GamessUS", "NO", "BENCH07.inp", fmt="gamess-inp", atoms=3)
        out = self.load("GamessUS", "NO", "BENCH07.out", fmt="gamess-out", atoms=3)
        self.assertEqual(inp.frames[0].molecule.symbols, ["O", "H", "Br"])
        self.assertAlmostEqual(bond(inp.frames[0], 0, 1), bond(out.frames[0], 0, 1), places=5)
        self.assertEqual(out.program, "PC GAMESS 6.2")
        self.assertEqual(out.jobs[0].program, "firefly")
        self.assertEqual(out.jobs[0].mult, 3)

    def test_irc(self):
        doc = self.load("GamessUS", "IRC", "exam11.out", fmt="gamess-out", atoms=3)
        self.assertEqual([f.kind for f in doc.frames], ["irc"] * 4)
        self.assertEqual([f.cycle for f in doc.frames], [0, 1, 2, 3])
        # values quoted in the input file's header comment
        for f, e, r in zip(doc.frames, [-91.5648510, -91.5673097, -91.5735346, -91.5814775],
                           [1.22136, 1.22533, 1.22802, 1.22974]):
            self.assertAlmostEqual(f.energy, e, places=6)
            self.assertAlmostEqual(bond(f, 0, 1), r, places=4)

    def test_cs_input(self):
        doc = self.load("GamessUS", "IRC", "exam11.inp", fmt="gamess-inp", atoms=3)
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1), 1.22136, places=4)

    def test_saddle_point(self):
        doc = self.load("GamessUS", "Saddle point", "Saddle.out", fmt="gamess-out", atoms=8)
        self.assertEqual(len(doc.frames), 4)
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertAlmostEqual(doc.frames[-1].energy, -224.7235200423, places=9)
        self.assertTrue(doc.jobs[0].converged)

    def test_failed_optimisation(self):
        doc = self.load("GamessUS", "Solvation", "Mo2X4_PCM.out", fmt="gamess-out", atoms=18)
        self.assertEqual([f.cycle for f in doc.frames], [1, 2, 3, 4, 5])
        self.assertIsNone(doc.frames[-1].energy)        # SCF did not converge
        self.assertAlmostEqual(doc.frames[2].energy, -289.0416429269, places=9)
        self.assertFalse(doc.jobs[0].converged)
        self.assertEqual(doc.frames[0].molecule.symbols[:2], ["Mo", "Mo"])
        inp = self.load("GamessUS", "Solvation", "Mo2X4_PCM.inp", fmt="gamess-inp", atoms=18)
        # units=bohr in $CONTRL
        self.assertAlmostEqual(bond(inp.frames[0], 0, 1), bond(doc.frames[0], 0, 1), places=4)

    def test_qmmm_energies_from_optimiser(self):
        doc = self.load("GamessUS", "QMMM", "qmmm.out", fmt="gamess-out", atoms=6)
        self.assertEqual(len(doc.frames), 8)
        self.assertAlmostEqual(doc.frames[0].energy, -77.9907577, places=7)  # QM+MM
        self.assertEqual(doc.frames[-1].kind, "final")

    def test_efp_fragments_are_included(self):
        doc = self.load("GamessUS", "EFP", "pyrene_nH2O_hess0-full_311.out",
                        fmt="gamess-out", atoms=26 + 44 * 3)
        self.assertEqual(len(doc.frames), 4)
        self.assertAlmostEqual(doc.frames[0].energy, -615.8544521252, places=9)
        self.assertAlmostEqual(doc.frames[1].energy, -615.8530075092, places=9)
        self.assertEqual(doc.frames[0].molecule.symbols[26:29], ["O", "H", "H"])

    def test_ghost_atoms(self):
        doc = self.load("GamessUS", "BSSE", "CH2_BSSE_C.out", fmt="gamess-out", atoms=3)
        self.assertEqual(doc.frames[0].molecule.symbols, ["C", "H", "H"])
        self.assertTrue(doc.warnings)
        self.assertAlmostEqual(doc.frames[0].energy, -36.0824119141, places=9)
        inp = self.load("GamessUS", "BSSE", "CH2.inp", fmt="gamess-inp", atoms=3)
        self.assertEqual(inp.jobs[0].mult, 3)

    def test_two_jobs(self):
        doc = self.load("GamessUS", "Two jobs", "CO-ION-DBL.out", fmt="gamess-out", atoms=1)
        self.assertEqual(len(doc.jobs), 2)
        self.assertEqual([f.job for f in doc.frames], [0, 1])
        self.assertEqual(doc.frames[0].molecule.symbols, ["Co"])
        self.assertAlmostEqual(doc.frames[0].energy, -1390.8069006967, places=9)
        self.assertEqual((doc.jobs[1].charge, doc.jobs[1].mult), (2, 4))

    def test_tddft_inline_basis(self):
        inp = self.load("GamessUS", "TDDFT", "TDMOL1B3LYP.inp", fmt="gamess-inp", atoms=33)
        out = self.load("GamessUS", "TDDFT", "TDMOL1B3LYP.out", fmt="gamess-out", atoms=33)
        self.assertAlmostEqual(out.frames[0].energy, -837.6285744131, places=9)
        self.assertEqual(sorted(inp.frames[0].molecule.symbols),
                         sorted(out.frames[0].molecule.symbols))

    def test_trajectories(self):
        doc = self.load("GamessUS", "BOMD", "sample.irc", fmt="gamess-irc", atoms=24)
        self.assertEqual(len(doc.frames), 201)
        self.assertEqual(doc.frames[0].kind, "md")
        self.assertAlmostEqual(doc.frames[0].energy, -611.23666, places=5)
        doc = self.load("GamessUS", "IRC", "ircdatafile", "ircdata", fmt="gamess-irc", atoms=3)
        self.assertEqual(len(doc.frames), 1001)
        doc = self.load("GamessUS", "TRJ", "gamess_namd_cropped.trj", fmt="gamess-trj",
                        atoms=49)
        self.assertEqual(len(doc.frames), 19)
        self.assertAlmostEqual(doc.frames[0].energy * 627.5094740631, -2587338.291992, places=3)
        self.assertEqual(doc.frames[0].molecule.symbols[2], "S")

    def test_punch_data_group(self):
        doc = self.load("GamessUS", "punch", "cube", "mep.dat", fmt="gamess-inp", atoms=340)
        syms = doc.frames[0].molecule.symbols
        self.assertEqual(syms.count("Zn"), 2)
        self.assertEqual(syms.count("N"), 8)


class TestFirefly(SampleCase):
    def test_versions(self):
        cases = [(("CIS", "H2o_CIS.out"), "PC GAMESS 7.0 (Dragon)"),
                 (("Optimization and frequencies", "H2O_opthess.out"), "PC GAMESS 7.1 (Firefly)"),
                 (("XMCQDPT", "monominus2_mcq.out"), "Firefly 8.0.0")]
        for parts, program in cases:
            doc = self.load("Firefly", *parts, fmt="gamess-out")
            self.assertEqual(doc.program, program)
            self.assertEqual(doc.jobs[0].program, "firefly")

    def test_converged_at_first_step(self):
        doc = self.load("Firefly", "Optimization and frequencies", "H2O_opthess.out", atoms=3)
        self.assertEqual(len(doc.frames), 1)
        self.assertEqual(doc.frames[0].kind, "final")
        self.assertAlmostEqual(doc.frames[0].energy, -76.0107465153, places=9)
        inp = self.load("Firefly", "Optimization and frequencies", "H2O_opthess.inp",
                        fmt="gamess-inp", atoms=3)
        self.assertAlmostEqual(bond(inp.frames[0], 0, 1), 0.9473301, places=5)

    def test_relaxed_scan(self):
        doc = self.load("Firefly", "PES scan", "SCAN.out", fmt="gamess-out", atoms=8)
        self.assertEqual(len(doc.frames), 50)
        self.assertEqual({f.kind for f in doc.frames}, {"scan"})
        self.assertEqual([f.cycle for f in doc.frames], list(range(1, 51)))
        self.assertAlmostEqual(doc.frames[0].energy, -224.8102019553, places=9)
        self.assertAlmostEqual(doc.frames[-1].energy, -224.8045925631, places=9)
        self.assertAlmostEqual(bond(doc.frames[0], 2, 7), 2.2831007, places=5)
        self.assertAlmostEqual(bond(doc.frames[1], 2, 7), 2.2581, places=3)
        self.assertEqual(doc.jobs[0].route, "SCFTYP=RHF RUNTYP=RSURFACE NZVAR=18 ICHARG=0 MULT=1")

    def test_saddle_and_tddft(self):
        doc = self.load("Firefly", "Saddle point", "Saddle.out", atoms=8)
        self.assertEqual(len(doc.frames), 4)
        self.assertAlmostEqual(doc.frames[-1].energy, -224.7235178393, places=9)
        doc = self.load("Firefly", "TDDFT", "CH4_TDDFT.out", atoms=5)
        self.assertAlmostEqual(doc.frames[0].energy, -40.5342533587, places=9)
        self.assertNotIn("EXETYP=CHECK", doc.jobs[0].route)  # '-$CONTRL' is a comment

    def test_xmcqdpt_charge(self):
        doc = self.load("Firefly", "XMCQDPT", "monominus2_mcq.out", atoms=47)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (-1, 2))


class TestGamessUK(SampleCase):
    def test_restart_optimisation(self):
        doc = self.load("GamessUK", "c2012_b.log", fmt="gamessuk-out", atoms=4)
        self.assertEqual(doc.program, "GAMESS-UK 6.3.2")
        self.assertEqual([f.cycle for f in doc.frames], [1, 2, 3, 4])
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertAlmostEqual(doc.frames[-1].energy, -113.221819805457, places=9)
        self.assertAlmostEqual(doc.frames[1].energy, -113.2216846, places=7)
        self.assertAlmostEqual(bond(doc.frames[-1], 0, 1), 1.2068965, places=5)
        self.assertAlmostEqual(bond(doc.frames[1], 0, 1), 1.206464, places=5)  # Z-matrix point
        self.assertTrue(doc.jobs[0].converged)
        self.assertEqual(doc.jobs[0].title, "h2co  - 3-21g - restart optimisation")

    def test_two_jobs(self):
        doc = self.load("GamessUK", "c2020_c.log", fmt="gamessuk-out", atoms=4)
        self.assertEqual(len(doc.jobs), 2)
        self.assertAlmostEqual(doc.frames[0].energy, -113.2213858582, places=9)
        self.assertAlmostEqual(doc.frames[1].energy, -113.4359962062, places=9)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 1))
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1), 1.203, places=5)


class TestNWChem(SampleCase):
    def test_optimisation_then_single_point(self):
        doc = self.load("NWChem", "ch4.out", fmt="nwchem-out", atoms=5)
        self.assertEqual(doc.program, "NWChem 6.1.1")
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle", "opt-cycle", "final",
                                                        "geometry"])
        self.assertEqual([j.route for j in doc.jobs], ["dft optimize", "dft"])
        self.assertAlmostEqual(doc.frames[0].energy, -40.449025510429, places=9)
        self.assertAlmostEqual(doc.frames[2].energy, -40.449145031129, places=9)
        self.assertAlmostEqual(doc.frames[3].energy, -40.449145031297, places=9)
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1), 1.09188, places=4)
        self.assertTrue(doc.jobs[0].converged)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 1))

    def test_external_geometry_input(self):
        with self.assertRaises(ValueError):
            load_path(sample("NWChem", "ch4.nw"))

    def test_bohr_and_symmetry(self):
        out = self.load("NWChem", "dft_meta.out", fmt="nwchem-out", atoms=5)
        self.assertEqual(len(out.frames), 3)
        self.assertAlmostEqual(out.frames[-1].energy, -40.535405093386, places=9)
        self.assertEqual(out.frames[-1].kind, "final")
        inp = self.load("NWChem", "dft_meta.nw", fmt="nwchem-inp", atoms=5)
        r = 1.177225798 * 3 ** 0.5 * 0.529177210903
        for k in range(1, 5):
            self.assertAlmostEqual(bond(inp.frames[0], 0, k), r, places=6)
        self.assertAlmostEqual(bond(out.frames[0], 0, 1), r, places=5)

    def test_task_without_geometry_print(self):
        doc = self.load("NWChem", "h2o_fukui_2.out", fmt="nwchem-out", atoms=3)
        self.assertEqual(len(doc.jobs), 2)
        self.assertAlmostEqual(doc.frames[0].energy, -76.010746507854, places=9)
        self.assertAlmostEqual(doc.frames[1].energy, -75.950964674020, places=9)
        self.assertEqual((doc.jobs[1].charge, doc.jobs[1].mult), (1, 2))

    def test_mp2_and_inputs(self):
        doc = self.load("NWChem", "hess_nh3_dimer.out", fmt="nwchem-out", atoms=8)
        self.assertAlmostEqual(doc.frames[0].energy, -112.926318600147, places=9)
        inp = self.load("NWChem", "hess_nh3_dimer.nw", fmt="nwchem-inp", atoms=8)
        self.assertEqual(len(inp.jobs), 2)
        self.assertAlmostEqual(bond(inp.frames[0], 0, 1), bond(doc.frames[0], 0, 1), places=5)
        prop = self.load("NWChem", "prop_h2o_geom.out", fmt="nwchem-out", atoms=3)
        self.assertAlmostEqual(prop.frames[0].energy, -74.914070644958, places=9)
        self.assertAlmostEqual(prop.frames[1].energy, -75.287102592542, places=9)
        self.load("NWChem", "prop_h2o_geom.nw", fmt="nwchem-inp", atoms=3)


class TestQChem(SampleCase):
    def test_optimisation(self):
        doc = self.load("QChem", "OPT_water.out", fmt="qchem-out", atoms=3)
        self.assertEqual(doc.program, "Q-Chem 3.1")
        self.assertEqual([f.kind for f in doc.frames], ["opt-cycle", "opt-cycle", "final"])
        self.assertEqual([f.cycle for f in doc.frames], [1, 2, 3])
        self.assertAlmostEqual(doc.frames[0].energy, -76.3877951457, places=9)
        self.assertAlmostEqual(doc.frames[-1].energy, -76.3885308759, places=9)
        self.assertAlmostEqual(bond(doc.frames[-1], 0, 1), 0.979507, places=5)
        job = doc.jobs[0]
        self.assertTrue(job.converged)
        self.assertEqual(job.route, "B-LYP/6-31G* opt")
        self.assertEqual((job.charge, job.mult), (0, 1))

    def test_zmatrix_input(self):
        doc = self.load("QChem", "OPT_water.in", fmt="qchem-inp", atoms=3)
        f = doc.frames[0]
        self.assertAlmostEqual(bond(f, 0, 1), 1.0, places=6)
        self.assertAlmostEqual(angle(f.molecule.coords[1], f.molecule.coords[0],
                                     f.molecule.coords[2]), 100.0, places=6)

    def test_frequency_job(self):
        doc = self.load("QChem", "DFTfreq_fluoro.out", fmt="qchem-out", atoms=5)
        self.assertAlmostEqual(doc.frames[0].energy, -137.5557825873, places=9)
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1), 1.388215, places=5)
        self.assertEqual(doc.jobs[0].route, "SLATER/6-311G(d,p) freq")
        inp = self.load("QChem", "DFTfreq_fluoro.in", fmt="qchem-inp", atoms=5)
        self.assertAlmostEqual(bond(inp.frames[0], 0, 1), 1.388215, places=5)


class TestPsi4(SampleCase):
    def test_finite_difference_frequencies(self):
        doc = self.load("PSI", "C8tCCfreq.out", fmt="psi4-out", atoms=8)
        self.assertEqual(doc.program, "Psi4 4.0.0-beta5")
        self.assertEqual(len(doc.frames), 1)  # displaced geometries are skipped
        self.assertAlmostEqual(doc.frames[0].energy, -303.391041442493, places=9)
        self.assertAlmostEqual(doc.frames[0].molecule.coords[0][0], -1.0027741075, places=9)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 3))
        self.assertEqual(doc.jobs[0].route, "frequencies('ccsd(t)', dertype='energy')")

    def test_input(self):
        doc = self.load("PSI", "C8tCCfreq.in", fmt="psi4-inp", atoms=8)
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 3))
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1), 2 * 0.7666986776, places=9)


class TestDetectionAndSanity(SampleCase):
    def test_orca_files_stay_with_orca(self):
        self.assertEqual(load_path(sample("ORCA", "Hess", "carb.out")).format, "orca-out")
        self.assertEqual(load_path(sample("ORCA", "H2O_tddft_abs_cd_spectra.inp")).format,
                         "orca-inp")

    def test_every_sample_file(self):
        if not os.path.isdir(SAMPLES):
            self.skipTest("samples not available")
        seen = 0
        for folder in FOLDERS:
            for dirpath, _, files in os.walk(os.path.join(SAMPLES, folder)):
                for fname in files:
                    if fname in NO_GEOMETRY:
                        continue
                    path = os.path.join(dirpath, fname)
                    with self.subTest(path=path):
                        if fname in EXPECTED_ERRORS:
                            with self.assertRaises(ValueError):
                                load_path(path)
                            continue
                        doc = load_path(path)
                        seen += 1
                        self.assertTrue(doc.frames)
                        for f in doc.frames:
                            self.assertLess(f.job, len(doc.jobs))
                            c = f.molecule.coords
                            if len(c) > 400:
                                continue
                            for a, b in itertools.combinations(range(len(c)), 2):
                                self.assertGreater(distance(c[a], c[b]), 0.5,
                                                   f"{f.kind} {f.cycle}: atoms {a + 1},{b + 1}")
        self.assertGreater(seen, 40)


class TestSynthetic(unittest.TestCase):
    def test_point_group_orders(self):
        for text, order in [("C1", 1), ("Cs", 2), ("Ci", 2), ("C2v", 4), ("C3v", 6),
                            ("D2h", 8), ("D3h", 12), ("D2d", 8), ("D3d", 12), ("S4", 4),
                            ("C2h", 4), ("D6h", 24), ("Td", 24), ("Th", 24), ("T", 12),
                            ("O", 24), ("Oh", 48)]:
            fam, n = parse_point_group(text)
            self.assertEqual(len(point_group_ops(fam, n)), order, text)
        self.assertEqual(parse_point_group("Cnv", "3"), ("CNV", 3))
        with self.assertRaises(ValueError):
            point_group_ops(*parse_point_group("Ih"))

    def test_expand_symmetry(self):
        s, c = expand_symmetry(["C", "H"], [[0, 0, 0], [0.63, 0.63, 0.63]], "TD")
        self.assertEqual(s, ["C", "H", "H", "H", "H"])
        s, c = expand_symmetry(["C", "C", "H"], [[0, 0, 0.665], [0, 0, -0.665],
                                                 [0, 0.92, 1.23]], "DNH", 2)
        self.assertEqual(len(s), 6)  # ethylene

    def test_gamess_c2v_input(self):
        text = (" $CONTRL SCFTYP=RHF ICHARG=0 MULT=1 $END\n $BASIS GBASIS=N31 NGAUSS=6 $END\n"
                " $DATA\nWater\nCnv 2\n\nO 8.0 0.0 0.0 0.0\nH 1.0 0.0 0.757 0.587\n $END\n")
        doc = load("water.inp", text)
        self.assertEqual(doc.format, "gamess-inp")
        self.assertEqual(doc.frames[0].molecule.symbols, ["O", "H", "H"])
        self.assertEqual((doc.jobs[0].charge, doc.jobs[0].mult), (0, 1))

    def test_gamess_zmt_rejected_hint(self):
        text = (" $CONTRL COORD=HINT $END\n $BASIS GBASIS=STO NGAUSS=3 $END\n $DATA\nt\nC1\n"
                "O 8.0 LC 0 0 0 - O\n $END\n")
        with self.assertRaises(ValueError):
            load("x.inp", text)

    def test_zmatrix(self):
        s, c = zmatrix_to_cartesian(["C", "H 1 1.09", "H 1 1.09 2 109.4712",
                                     "H 1 1.09 2 109.4712 3 120", "H 1 r 2 a 3 -120", "",
                                     "r = 1.09", "a 109.4712"])
        self.assertEqual(s, ["C", "H", "H", "H", "H"])
        for i, j in itertools.combinations(range(1, 5), 2):
            self.assertAlmostEqual(distance(c[i], c[j]), 1.7800, places=3)

    def test_qchem_multijob_input(self):
        text = ("$molecule\n0 1\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.24\n$end\n$rem\n"
                "METHOD b3lyp\nBASIS 6-31G*\nJOBTYPE opt\n$end\n\n@@@\n\n$molecule\nread\n"
                "$end\n$rem\nMETHOD b3lyp\nBASIS 6-31G*\nJOBTYPE freq\n$end\n")
        doc = load("w.in", text)
        self.assertEqual(doc.format, "qchem-inp")
        self.assertEqual(len(doc.jobs), 2)
        self.assertEqual([j.route for j in doc.jobs], ["b3lyp/6-31G* opt", "b3lyp/6-31G* freq"])
        self.assertEqual(len(doc.frames), 2)
        self.assertEqual(doc.jobs[1].charge, 0)

    def test_nwchem_input_units_and_symmetry(self):
        text = ("start w\ngeometry units bohr\n symmetry c2v\n O 0 0 0\n H 0 1.43 1.11\nend\n"
                "charge 0\ntask scf optimize\n")
        doc = load("w.nw", text)
        self.assertEqual(doc.format, "nwchem-inp")
        self.assertEqual(len(doc.frames[0].molecule), 3)
        self.assertAlmostEqual(bond(doc.frames[0], 0, 1),
                               (1.43 ** 2 + 1.11 ** 2) ** 0.5 * 0.529177210903, places=6)
        self.assertEqual(doc.jobs[0].route, "scf optimize")

    def test_psi4_zmatrix_input(self):
        text = ("molecule h2o {\n0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5\n}\n\n"
                "set basis cc-pvdz\noptimize('scf')\n")
        doc = load("input.dat", text)
        self.assertEqual(doc.format, "psi4-inp")
        f = doc.frames[0]
        self.assertAlmostEqual(angle(f.molecule.coords[1], f.molecule.coords[0],
                                     f.molecule.coords[2]), 104.5, places=6)
        self.assertEqual(doc.jobs[0].route, "optimize('scf')")

    def test_psi4_optimisation_output(self):
        geom = ("    Geometry (in Angstrom), charge = 0, multiplicity = 1:\n\n"
                "       Center              X                  Y                   Z\n"
                "    ------------   -----------------  -----------------  -----------------\n"
                "           O          0.000000000000     0.000000000000    {z:.12f}\n"
                "           H          0.000000000000    -0.750000000000     0.500000000000\n"
                "           H          0.000000000000     0.750000000000     0.500000000000\n\n")
        text = ("    Psi4: An Open-Source Ab Initio Electronic Structure Package\n"
                "                               Psi4 1.3.2 release\n\n"
                "  ==> Input File <==\n\n------------------\nmolecule {\n0 1\nO\nH 1 0.96\n"
                "H 1 0.96 2 104.5\n}\noptimize('scf')\nfrequencies('scf')\n------------------\n")
        for k, z in enumerate((-0.07, -0.065, -0.064)):
            text += geom.format(z=z) + f"    Total Energy =    -76.0{k}\n\n"
        text += "\t\t\t\t\t****  Optimization is complete!  (in 3 steps) ****\n"
        text += "Final optimized geometry and variables:\n\n    O   0.0 0.0 -0.064\n" \
                "    H   0.0 -0.75 0.5\n    H   0.0 0.75 0.5\n\n"
        text += geom.format(z=-0.064) + "    Total Energy =    -76.02\n"
        doc = load("opt.out", text)
        self.assertEqual(doc.format, "psi4-out")
        self.assertEqual(doc.program, "Psi4 1.3.2")
        self.assertEqual(len(doc.jobs), 2)
        kinds = [(f.job, f.kind, f.cycle) for f in doc.frames]
        self.assertEqual(kinds, [(0, "opt-cycle", 1), (0, "opt-cycle", 2), (0, "final", 3),
                                 (1, "geometry", None)])
        self.assertTrue(doc.jobs[0].converged)
        self.assertAlmostEqual(doc.frames[2].energy, -76.02)


if __name__ == "__main__":
    unittest.main()
