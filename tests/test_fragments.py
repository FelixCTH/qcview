import unittest

from qcview.formats.xyz import parse_xyz
from qcview.geometry import GROUPS, GeometryError, Molecule, angle, dihedral, distance, place

from .test_geometry import BUTANE


def butane():
    return parse_xyz(BUTANE).frames[0].molecule


class PlaceTests(unittest.TestCase):
    def test_nerf_matches_measurements(self):
        a, b, c = [0.3, 1.2, -0.4], [0.0, 0.0, 0.0], [1.5, 0.1, 0.2]
        for phi in (-150.0, -60.0, 0.0, 45.0, 120.0, 180.0):
            d = place(a, b, c, 1.234, 111.0, phi)
            self.assertAlmostEqual(distance(c, d), 1.234, places=9)
            self.assertAlmostEqual(angle(b, c, d), 111.0, places=6)
            self.assertAlmostEqual((dihedral(a, b, c, d) - phi + 180) % 360 - 180, 0.0, places=6)


class GroupTests(unittest.TestCase):
    def test_every_group_is_sane(self):
        for key, spec in GROUPS.items():
            m = Molecule(["C", "H"], [[0, 0, 0], [1.09, 0, 0]])
            new = m.add_group(key, 1)  # replace the H
            self.assertEqual(len(m), 1 + len(spec["atoms"]), key)
            self.assertEqual(new[0], 1)
            coords = m.coords
            for i in range(len(m)):
                for j in range(i + 1, len(m)):
                    self.assertGreater(distance(coords[i], coords[j]), 0.85, f"{key}: atoms {i},{j}")
            # all group atoms connected to the parent carbon
            self.assertEqual(m.component(0), set(range(len(m))), key)

    def test_phenyl_ring_closes(self):
        m = Molecule(["C", "H"], [[0, 0, 0], [1.09, 0, 0]])
        new = m.add_group("Ph", 1)
        ring = new[:6]
        self.assertAlmostEqual(distance(m.coords[ring[4]], m.coords[ring[5]]), 1.39, places=6)
        # ring order is ortho'(2) - ipso(0) - ortho(1) - meta(3): planar ring -> dihedral 0
        self.assertAlmostEqual(dihedral(*(m.coords[ring[i]] for i in (2, 0, 1, 3))), 0.0, places=6)

    def test_replace_hydrogen_keeps_direction_and_staggers(self):
        m = butane()
        h = 4  # H on C1
        direction_before = [m.coords[h][k] - m.coords[0][k] for k in range(3)]
        new = m.add_group("CH3", h)
        self.assertEqual(len(m), 14 - 1 + 4)
        anchor = new[0]
        self.assertAlmostEqual(distance(m.coords[0], m.coords[anchor]), 1.52, places=6)
        after = [m.coords[anchor][k] - m.coords[0][k] for k in range(3)]
        cosang = sum(p * q for p, q in zip(direction_before, after)) / (
            distance([0, 0, 0], direction_before) * distance([0, 0, 0], after))
        self.assertAlmostEqual(cosang, 1.0, places=9)
        # new methyl hydrogens should be staggered relative to C1's other substituents
        for hh in new[1:]:
            dih = abs(dihedral(m.coords[1], m.coords[0], m.coords[anchor], m.coords[hh]))
            self.assertTrue(min(abs(dih - 60), abs(dih - 180)) < 1.0, dih)

    def test_attach_to_non_terminal_atom(self):
        m = Molecule(["C"], [[0, 0, 0]])
        m.add_group("OH", 0)
        self.assertEqual(m.symbols, ["C", "O", "H"])

    def test_unknown_group(self):
        with self.assertRaises(GeometryError):
            butane().add_group("XYZ", 0)


class FragmentTests(unittest.TestCase):
    def test_component_and_set_positions(self):
        m = Molecule(["H", "H", "He"], [[0, 0, 0], [0.74, 0, 0], [5, 0, 0]])
        self.assertEqual(m.component(0), {0, 1})
        self.assertEqual(m.component(2), {2})
        m.set_positions([0, 1], [[1, 1, 1], [1.74, 1, 1]])
        self.assertEqual(m.coords[1], [1.74, 1.0, 1.0])
        with self.assertRaises(GeometryError):
            m.set_positions([0], [[1, 2]])
        with self.assertRaises(GeometryError):
            m.set_positions([0], [[float("nan"), 0, 0]])


if __name__ == "__main__":
    unittest.main()
