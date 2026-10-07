import math
import os
import unittest

from qcview.fileio import load, load_path, parse_orca_input, to_orca_input, to_xyz, parse_xyz
from qcview.geometry import GeometryError, Molecule

# n-butane, staggered (anti) - heavy atoms 0..3
BUTANE = """14
butane
C    -1.9032   -0.1306    0.0000
C    -0.5925    0.6630    0.0000
C     0.5925   -0.3013    0.0000
C     1.9032    0.4924    0.0000
H    -2.7539    0.5552    0.0000
H    -1.9757   -0.7783    0.8805
H    -1.9757   -0.7783   -0.8805
H    -0.5401    1.3134    0.8771
H    -0.5401    1.3134   -0.8771
H     0.5401   -0.9517    0.8771
H     0.5401   -0.9517   -0.8771
H     2.7539   -0.1934    0.0000
H     1.9757    1.1401    0.8805
H     1.9757    1.1401   -0.8805
"""

BENZENE = """6
ring
C 1.3970 0.0000 0
C 0.6985 1.2098 0
C -0.6985 1.2098 0
C -1.3970 0.0000 0
C -0.6985 -1.2098 0
C 0.6985 -1.2098 0
"""


def butane():
    return parse_xyz(BUTANE).frames[0].molecule


def pairwise(mol, atoms):
    return {(a, b): mol.measure([a, b]) for a in atoms for b in atoms if a < b}


class MeasureTests(unittest.TestCase):
    def test_basic_values(self):
        m = Molecule(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        self.assertAlmostEqual(m.measure([0, 1]), 0.96)
        self.assertAlmostEqual(m.measure([1, 0, 2]), 90.0)

    def test_dihedral_sign(self):
        m = Molecule(["C"] * 4, [[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]])
        self.assertAlmostEqual(m.measure([0, 1, 2, 3]), 90.0)
        m.coords[3] = [0, -1, 1]
        self.assertAlmostEqual(m.measure([0, 1, 2, 3]), -90.0)

    def test_butane_bonds_and_anti(self):
        m = butane()
        self.assertEqual(len(m.bonds()), 13)
        self.assertAlmostEqual(abs(m.measure([0, 1, 2, 3])), 180.0, places=1)
        self.assertEqual(len(m.angle_table()), 2 * 6 + 2 * 6)  # CH3: 6 angles, CH2: 6 angles


class EditTests(unittest.TestCase):
    def test_set_distance_moves_fragment_rigidly(self):
        m = butane()
        right = m.side(1, 2)
        self.assertEqual(right, {2, 3, 9, 10, 11, 12, 13})
        before = pairwise(m, sorted(right))
        left_before = [list(m.coords[a]) for a in range(14) if a not in right]
        m.set_distance(1, 2, 1.70)
        self.assertAlmostEqual(m.measure([1, 2]), 1.70, places=9)
        for k, v in pairwise(m, sorted(right)).items():
            self.assertAlmostEqual(v, before[k], places=9)
        self.assertEqual(left_before, [m.coords[a] for a in range(14) if a not in right])

    def test_set_distance_atom_mode(self):
        m = butane()
        m.set_distance(0, 4, 1.20, mode="atom")
        self.assertAlmostEqual(m.measure([0, 4]), 1.20, places=9)

    def test_set_angle(self):
        m = butane()
        cc = m.measure([1, 2])
        for target in (95.0, 120.0, 150.0, 180.0):
            m.set_angle(0, 1, 2, target)
            self.assertAlmostEqual(m.measure([0, 1, 2]), target, places=6)
            self.assertAlmostEqual(m.measure([1, 2]), cc, places=9)

    def test_set_dihedral(self):
        m = butane()
        for target in (60.0, -60.0, 0.0, 120.0, 179.0, -179.0, 270.0):
            m.set_dihedral(0, 1, 2, 3, target)
            expected = (target + 180) % 360 - 180
            self.assertAlmostEqual(m.measure([0, 1, 2, 3]), expected, places=6)
        # all bond lengths unchanged by torsion
        for i, j, d in m.bond_table():
            self.assertLess(d, 1.2 if "H" in (m.symbols[i], m.symbols[j]) else 1.6)

    def test_ring_requires_atom_mode(self):
        m = parse_xyz(BENZENE).frames[0].molecule
        with self.assertRaises(GeometryError):
            m.set_distance(0, 1, 1.5)
        with self.assertRaises(GeometryError):
            m.set_dihedral(0, 1, 2, 3, 30)
        m.set_distance(0, 1, 1.5, mode="atom")
        self.assertAlmostEqual(m.measure([0, 1]), 1.5)

    def test_delete_add_element_bonds(self):
        m = butane()
        m.delete_atoms([4])
        self.assertEqual(len(m), 13)
        new = m.add_atom("H", attach_to=0)
        self.assertAlmostEqual(m.measure([0, new]), 0.31 + 0.76)
        self.assertGreater(m.measure([1, 0, new]), 100)
        m.set_element(new, "F")
        self.assertEqual(m.symbols[new], "F")
        with self.assertRaises(GeometryError):
            m.set_element(new, "Qq")
        self.assertFalse(m.toggle_bond(0, 1))
        self.assertNotIn((0, 1), m.bonds())
        self.assertTrue(m.toggle_bond(0, 1))
        self.assertIn((0, 1), m.bonds())
        m.delete_atoms([0])
        self.assertTrue(all(a < len(m) and b < len(m) for a, b in m.bonds()))


SAMPLES = r"C:\Chemcraft\samples\ORCA"


@unittest.skipUnless(os.path.isdir(SAMPLES), "Chemcraft ORCA samples not present")
class OrcaSampleTests(unittest.TestCase):
    def test_optimisation(self):
        d = load_path(os.path.join(SAMPLES, "Hess", "carb.out"))
        self.assertEqual(len(d.frames), 12)
        self.assertEqual(d.frames[0].kind, "opt-cycle")
        self.assertEqual(d.frames[-1].kind, "final")
        self.assertAlmostEqual(d.frames[0].energy, -227.826532954861)
        self.assertTrue(d.jobs[0].converged)

    def test_smaller_fragment_moves(self):
        m = load_path(os.path.join(SAMPLES, "Hess", "carb.out")).frames[-1].molecule
        self.assertEqual(m.symbols, ["C", "H", "H", "H", "C", "O", "O", "H"])
        before = [list(c) for c in m.coords]
        m.set_dihedral(7, 6, 4, 5, 180.0)  # H8-O7-C5-O6: syn -> anti acid
        self.assertAlmostEqual(abs(m.measure([7, 6, 4, 5])), 180.0, places=6)
        self.assertEqual([a for a in range(8) if m.coords[a] != before[a]], [7])
        m.set_angle(4, 6, 7, 120.0)        # C5-O7-H8: only H8 should move
        self.assertAlmostEqual(m.measure([4, 6, 7]), 120.0, places=6)
        self.assertEqual([a for a in range(8) if m.coords[a] != before[a]], [7])
        m.set_distance(7, 6, 1.0)          # H8-O7 written in reverse order: still moves H8
        self.assertAlmostEqual(m.measure([6, 7]), 1.0, places=9)
        self.assertEqual([a for a in range(8) if m.coords[a] != before[a]], [7])

    def test_compound_job_and_input_roundtrip(self):
        d = load_path(os.path.join(SAMPLES, "Multy_step_jobs", "AAA1.out"))
        self.assertEqual(len(d.jobs), 6)
        self.assertIn("Pt", d.frames[0].molecule.symbols)
        f = d.frames[-1]
        text = to_orca_input(f.molecule, d, f.job)
        self.assertIn("! OPT RKS B97", text)
        self.assertEqual(text.count("* xyz 0 1"), 1)
        again = parse_orca_input(text).frames[0].molecule
        self.assertEqual(again.symbols, f.molecule.symbols)

    def test_two_jobs_in_one_input(self):
        d = load_path(os.path.join(SAMPLES, "H2O_xyz_opt_freq_compound_jobs.out"))
        self.assertEqual(len(d.jobs), 2)
        self.assertEqual(d.frames[-1].job, 1)
        text = to_orca_input(d.frames[-1].molecule, d, 1)
        self.assertIn("NumFreq", text)
        self.assertNotIn("xyzfile", text)


EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


class ExampleOutputTests(unittest.TestCase):
    """Real ORCA 6.1.1 outputs shipped in examples/."""

    def load(self, name):
        return load_path(os.path.join(EXAMPLES, name))

    def test_water_opt(self):
        d = self.load("01_water_opt.out")
        self.assertEqual(d.program, "ORCA 6.1.1")
        self.assertEqual(len(d.frames), 6)
        self.assertEqual(d.frames[-1].kind, "final")
        m = d.frames[-1].molecule
        self.assertAlmostEqual(m.measure([1, 0, 2]), 104.05, places=1)

    def test_multijob(self):
        d = self.load("04_methanol_multijob.out")
        self.assertEqual(len(d.jobs), 2)
        self.assertTrue(d.jobs[0].converged)
        self.assertEqual(d.frames[-1].job, 1)
        self.assertIn("Freq", to_orca_input(d.frames[-1].molecule, d, 1))

    def test_metal_complex(self):
        m = self.load("05_cisplatin_opt.out").frames[-1].molecule
        self.assertEqual(m.symbols[:3], ["Pt", "Cl", "Cl"])
        self.assertEqual(len(m.bonds()), 10)  # 4 Pt-L + 6 N-H


class RoundTripTests(unittest.TestCase):
    def test_xyz_roundtrip(self):
        m = butane()
        again = load("x.xyz", to_xyz(m, "test")).frames[0].molecule
        self.assertEqual(again.symbols, m.symbols)
        for a, b in zip(again.coords, m.coords):
            for u, v in zip(a, b):
                self.assertAlmostEqual(u, v, places=7)


if __name__ == "__main__":
    unittest.main()
