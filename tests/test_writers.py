import os
import unittest

from qcview.formats import load, load_path
from qcview.geometry import Molecule
from qcview.writers import WRITERS, export

from .test_geometry import BUTANE
from qcview.formats.xyz import parse_xyz

# file name used when reading an export back (the extension guides format detection)
READBACK_NAME = {
    "xyz": "t.xyz", "orca": "t.inp", "gaussian": "t.gjf", "qchem": "t.in", "psi4": "t.dat",
    "nwchem": "t.nw", "gamess": "t.inp", "molpro": "t.com", "mopac": "t.mop", "turbomole": "coord",
    "mol": "t.mol", "pdb": "t.pdb", "poscar": "POSCAR",
}


def butane():
    return parse_xyz(BUTANE).frames[0].molecule


def same(a: Molecule, b: Molecule, tol):
    return a.symbols == b.symbols and all(
        abs(p - q) <= tol for u, v in zip(a.coords, b.coords) for p, q in zip(u, v))


class WriterTests(unittest.TestCase):
    def test_every_writer_round_trips(self):
        mol = butane()
        mol.cell = [[10.0, 0, 0], [0, 11.0, 0], [0, 0, 12.0]]
        for key in WRITERS:
            with self.subTest(writer=key):
                text = export(key, mol, None, 0, 1, 2)
                self.assertTrue(text.endswith("\n"))
                doc = load(READBACK_NAME[key], text)
                back = doc.frames[-1].molecule
                tol = 1e-3 if key in ("mol", "pdb") else 1e-5  # fixed-width formats round
                self.assertTrue(same(mol, back, tol), f"{key}: coordinates differ after reading back")
                if key not in ("xyz", "mol", "pdb", "turbomole", "poscar"):
                    job = doc.jobs[doc.frames[-1].job]
                    self.assertEqual((job.charge, job.mult), (1, 2), key)

    def test_poscar_needs_cell(self):
        with self.assertRaises(ValueError):
            export("poscar", butane())

    def test_mopac_spin_keyword(self):
        self.assertIn("TRIPLET", export("mopac", butane(), None, 0, 0, 3))


GAUSSIAN = r"C:\Chemcraft\samples\Gaussian"


@unittest.skipUnless(os.path.isdir(GAUSSIAN), "Chemcraft Gaussian samples not present")
class GaussianTemplateTests(unittest.TestCase):
    def test_route_reused_from_gaussian_output(self):
        for name in sorted(os.listdir(GAUSSIAN)):
            if not name.lower().endswith((".log", ".out")):
                continue
            doc = load_path(os.path.join(GAUSSIAN, name))
            job = doc.jobs[doc.frames[-1].job]
            if job.program != "gaussian" or not job.route:
                continue
            text = export("gaussian", doc.frames[-1].molecule, doc, doc.frames[-1].job)
            route_line = next(l for l in text.splitlines() if l.startswith("#"))
            first_kw = job.route.split()[1] if len(job.route.split()) > 1 else ""
            if "check" not in job.route.lower():
                self.assertIn(first_kw.lower(), route_line.lower(), name)
            self.assertNotIn("geom=check", route_line.lower())
            return
        self.skipTest("no Gaussian output with a route found")


if __name__ == "__main__":
    unittest.main()
