"""Readers for periodic codes (VASP, Quantum ESPRESSO, CRYSTAL) and structure formats
(Molden, MDL MOL/SDF, MOL2, PDB, CIF, GROMACS, HyperChem, Tinker, SHELX, plain coordinates).

Sample-file tests use the third-party Chemcraft sample collection when it is installed and
are skipped otherwise; the synthetic tests always run."""

import math
import os
import unittest

from qcview import formats
from qcview.formats import load, load_path
from qcview.formats.cif import cell_parameters, expand_symmetry, parse_symop
from qcview.model import HARTREE_TO_EV

SAMPLES = r"C:\Chemcraft\samples"
KCAL = 627.5094740631


def sample(*parts):
    return os.path.join(SAMPLES, *parts)


def need(path):
    if not os.path.exists(path):
        raise unittest.SkipTest(f"sample not available: {path}")
    return path


def dist(mol, i, j):
    return math.dist(mol.coords[i], mol.coords[j])


def min_distance(mol):
    """Shortest interatomic distance (grid search, fine for 20k atoms)."""
    if len(mol) < 2:
        return float("inf")
    size = 1.0
    grid = {}
    for i, (x, y, z) in enumerate(mol.coords):
        grid.setdefault((int(math.floor(x / size)), int(math.floor(y / size)),
                         int(math.floor(z / size))), []).append(i)
    best = float("inf")
    for (a, b, c), members in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    other = grid.get((a + dx, b + dy, c + dz))
                    if not other:
                        continue
                    for i in members:
                        for j in other:
                            if j > i:
                                best = min(best, math.dist(mol.coords[i], mol.coords[j]))
    return best


def bond_length(mol, sym_a, sym_b):
    """Shortest distance between an atom of element a and one of element b."""
    best = float("inf")
    for i, s in enumerate(mol.symbols):
        if s != sym_a:
            continue
        for j, t in enumerate(mol.symbols):
            if t == sym_b and j != i:
                best = min(best, dist(mol, i, j))
    return best


class SampleCase(unittest.TestCase):
    def load(self, *parts, fmt=None, frames=None, atoms=None):
        doc = load_path(need(sample(*parts)))
        if fmt:
            self.assertEqual(doc.format, fmt)
        if frames is not None:
            self.assertEqual(len(doc.frames), frames)
        if atoms is not None:
            self.assertEqual(len(doc.frames[-1].molecule), atoms)
        for f in doc.frames[:200]:
            self.assertGreater(min_distance(f.molecule), 0.5, f"close contact in {parts[-1]}")
        return doc

    def assertCell(self, mol, a, b, c, alpha=None, beta=None, gamma=None, places=3):
        self.assertIsNotNone(mol.cell)
        p = cell_parameters(mol.cell)
        for got, want in zip(p, (a, b, c, alpha, beta, gamma)):
            if want is not None:
                self.assertAlmostEqual(got, want, places=places)


# ---------------------------------------------------------------- VASP

class TestVasp(SampleCase):
    def test_poscar_vasp4_species_from_title(self):
        doc = self.load("VASP", "poscar", "BiI3-hex-POSCAR", fmt="vasp-poscar", frames=1, atoms=24)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols.count("Bi"), 6)
        self.assertEqual(mol.symbols.count("I"), 18)
        self.assertCell(mol, 7.82345, 7.82345, 22.94449, 90, 90, 120, places=3)
        self.assertTrue(any("Periodic" in w for w in doc.warnings))

    def test_poscar_scaled_fcc_and_comments(self):
        mol = self.load("VASP", "poscar", "bulk-Cu-POSCAR", fmt="vasp-poscar", atoms=1).frames[0].molecule
        self.assertEqual(mol.symbols, ["Cu"])
        self.assertCell(mol, 3.65 / math.sqrt(2), 3.65 / math.sqrt(2), 3.65 / math.sqrt(2), 60, 60, 60)

    def test_poscar_h2o_direct(self):
        mol = self.load("VASP", "poscar", "H2O-POSCAR", fmt="vasp-poscar", atoms=3).frames[0].molecule
        self.assertEqual(mol.symbols, ["O", "H", "H"])
        self.assertAlmostEqual(dist(mol, 0, 1), 0.9726, places=3)

    def test_outcar(self):
        doc = self.load("VASP", "outcar", "CO2-freq-OUTCAR.out", fmt="vasp-outcar", frames=19, atoms=3)
        first = doc.frames[0]
        self.assertAlmostEqual(first.energy * HARTREE_TO_EV, -22.984327, places=5)
        self.assertEqual(first.molecule.symbols, ["C", "O", "O"])
        self.assertAlmostEqual(dist(first.molecule, 0, 2), 2.32661 - 1.15001, places=4)
        self.assertCell(first.molecule, 15, 15, 15, 90, 90, 90)
        self.assertTrue(doc.program.startswith("VASP 5.2.2"))

    def test_xdatcar(self):
        doc = self.load("VASP", "XDatCar", "XDATCAR.out", fmt="vasp-xdatcar", frames=150, atoms=114)
        self.assertEqual(doc.frames[0].kind, "md")
        self.assertCell(doc.frames[0].molecule, 10.2348, 10.2348, 31.5942, 90, 90, 90)

    def test_vasprun_xml(self):
        doc = self.load("VASP", "XML", "vasprun.xml", fmt="vasp-xml", frames=16, atoms=6)
        self.assertAlmostEqual(doc.frames[-1].energy * HARTREE_TO_EV, -35.35459996, places=6)

    def test_movie(self):
        doc = self.load("VASP", "movie", "movie.vasp", fmt="vasp-movie", frames=8, atoms=61)
        self.assertCell(doc.frames[0].molecule, 10.0, 12.7212, 21.92715, 90, 90, 90)

    def test_poscar_synthetic_cartesian_negative_scale(self):
        text = ("NaCl\n-179.4\n5.64 0 0\n0 5.64 0\n0 0 5.64\nNa Cl\n1 1\nCartesian\n"
                "0 0 0\n2.82 0 0\n")
        mol = load("POSCAR", text).frames[0].molecule
        self.assertAlmostEqual(abs(mol.cell[0][0] * mol.cell[1][1] * mol.cell[2][2]), 179.4, places=3)
        self.assertAlmostEqual(dist(mol, 0, 1), 2.82 * (179.4 / 5.64 ** 3) ** (1 / 3), places=6)

    def test_poscar_without_species_raises(self):
        text = "comment 123\n1.0\n3 0 0\n0 3 0\n0 0 3\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n"
        with self.assertRaises(ValueError) as cm:
            formats.load("POSCAR", text)
        self.assertIn("POTCAR", str(cm.exception))


# ---------------------------------------------------------------- Quantum ESPRESSO

class TestEspresso(SampleCase):
    def test_input_ibrav4_alat(self):
        doc = self.load("QuantumEspresso", "grafeno.scf.in", fmt="espresso-in", frames=1, atoms=2)
        a = 4.659148776909795 * 0.529177210903
        self.assertCell(doc.frames[0].molecule, a, a, a * 2.955085848, 90, 90, 120)

    def test_input_ibrav0_angstrom(self):
        doc = self.load("QuantumEspresso", "RIO12_3D_qe_opt_cell_kpoints333_Grimme_d2.inp",
                        fmt="espresso-in", atoms=80)
        mol = doc.frames[0].molecule
        self.assertAlmostEqual(mol.cell[0][0], 15.019980314, places=6)
        self.assertCell(mol, math.hypot(15.019980314, 0.024222469), math.hypot(7.403247277, 13.065408623),
                        7.041422575)

    def test_neb_images(self):
        doc = self.load("QuantumEspresso", "NEB_crd", "110Au_dif_H_2_surf1_5im_manual.crd",
                        fmt="espresso-in", frames=5, atoms=49)
        self.assertEqual(doc.frames[0].note, "First image")

    def test_scf_output(self):
        doc = self.load("QuantumEspresso", "grafeno.scf.out", fmt="espresso-out", frames=1, atoms=2)
        self.assertAlmostEqual(doc.frames[0].energy, -22.79691955 / 2, places=6)

    def test_vcrelax_output(self):
        doc = self.load("QuantumEspresso", "grafeno.vcrelax.out", fmt="espresso-out", frames=33, atoms=2)
        self.assertAlmostEqual(doc.frames[0].energy, -22.79499641 / 2, places=7)
        self.assertAlmostEqual(doc.frames[-1].energy, -22.79652573 / 2, places=7)
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertTrue(doc.jobs[0].converged)
        # last CELL_PARAMETERS (alat= 4.63039559) differs from the initial cell
        self.assertNotAlmostEqual(cell_parameters(doc.frames[0].molecule.cell)[2],
                                  cell_parameters(doc.frames[-1].molecule.cell)[2], places=3)

    def test_large_vc_relax(self):
        doc = self.load("QuantumEspresso", "mg.vc-rx.out", fmt="espresso-out", frames=70, atoms=88)
        self.assertEqual(doc.frames[-1].kind, "final")

    def test_rio12_log(self):
        doc = self.load("QuantumEspresso", "RIO12_3D_qe_opt_cell_kpoints333_Grimme_d2.log",
                        fmt="espresso-out", frames=25, atoms=80)
        self.assertAlmostEqual(doc.frames[-1].energy, -933.39379334 / 2, places=7)

    def test_ibrav_fcc_and_crystal_positions(self):
        text = """&control
 calculation='scf'
/
&system
 ibrav=2, celldm(1)=10.2, nat=2, ntyp=1, ecutwfc=30
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 4 4 4 0 0 0
"""
        mol = load("si.in", text).frames[0].molecule
        a = 10.2 * 0.529177210903
        self.assertCell(mol, a / math.sqrt(2), a / math.sqrt(2), a / math.sqrt(2), 60, 60, 60)
        self.assertAlmostEqual(dist(mol, 0, 1), a * math.sqrt(3) / 4, places=6)

    def test_ibrav_A_parameter_hexagonal(self):
        text = ("&system\n ibrav=4, A=2.46, C=6.70, nat=1, ntyp=1\n/\n"
                "ATOMIC_SPECIES\nC 12 C.UPF\nATOMIC_POSITIONS angstrom\nC 0 0 0\n")
        mol = load("g.in", text).frames[0].molecule
        self.assertCell(mol, 2.46, 2.46, 6.70, 90, 90, 120)


# ---------------------------------------------------------------- CRYSTAL

class TestCrystal(SampleCase):
    def test_optimisation_output(self):
        doc = self.load("CRYSTAL", "gaba_l.out", fmt="crystal-out", frames=12, atoms=16)
        self.assertAlmostEqual(doc.frames[0].energy, -442.06958388088, places=8)
        self.assertAlmostEqual(doc.frames[-1].energy, -442.08496970021, places=8)
        self.assertEqual(doc.frames[-1].kind, "final")
        self.assertTrue(doc.jobs[0].converged)
        self.assertCell(doc.frames[-1].molecule, 5.565, 5.565, 4.684, 90, 90, 90)
        self.assertEqual(doc.program, "CRYSTAL09")
        # final C and O of urea share x, y; their z values are listed in the Cartesian block
        mol = doc.frames[-1].molecule
        self.assertAlmostEqual(dist(mol, 0, 2), 1.651999538037 + 1.776393998586, places=5)

    def test_crystal17_single_point(self):
        doc = self.load("CRYSTAL", "Crystal17", "l-alanine_631_SHG.out", fmt="crystal-out",
                        frames=1, atoms=52)
        self.assertAlmostEqual(doc.frames[0].energy, -1294.7387550005, places=8)
        self.assertCell(doc.frames[0].molecule, 6.032, 12.343, 5.784, 90, 90, 90)

    def test_opt_file(self):
        doc = self.load("CRYSTAL", "SCAN1_-1359.6228_DISP_0.opt", fmt="crystal-geom", atoms=40)
        self.assertAlmostEqual(doc.frames[0].energy, -5273.2001494785, places=8)
        mol = doc.frames[0].molecule
        self.assertAlmostEqual(mol.cell[0][0], 9.27407645593, places=8)
        self.assertEqual(mol.symbols.count("Si"), 11)

    def test_fort34_symmetry_expansion(self):
        # urea, P-421m, 8 Cartesian operators (orthogonal cell): 5 irreducible -> 16 atoms
        a, c = 5.565, 4.684
        ops = [((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0)), ((-1, 0, 0, 0, -1, 0, 0, 0, 1), (0, 0, 0)),
               ((1, 0, 0, 0, -1, 0, 0, 0, -1), (.5, .5, 0)), ((-1, 0, 0, 0, 1, 0, 0, 0, -1), (.5, .5, 0)),
               ((0, 1, 0, 1, 0, 0, 0, 0, 1), (.5, .5, 0)), ((0, -1, 0, -1, 0, 0, 0, 0, 1), (.5, .5, 0)),
               ((0, -1, 0, 1, 0, 0, 0, 0, -1), (0, 0, 0)), ((0, 1, 0, -1, 0, 0, 0, 0, -1), (0, 0, 0))]
        lines = ["3 1 1", f"{a} 0 0", f"0 {a} 0", f"0 0 {c}", "8"]
        for rot, t in ops:
            lines += [" ".join(str(x) for x in rot[k:k + 3]) for k in (0, 3, 6)]
            lines.append(f"{t[0] * a} {t[1] * a} {t[2] * c}")
        asym = [(6, 0, .5, .326), (8, 0, .5, -.4047), (7, .1459, -.3541, .1766),
                (1, .2575, -.2425, .2827), (1, .1441, -.3559, -.038)]
        lines.append(str(len(asym)))
        lines += [f"{z} {x * a} {y * a} {zz * c}" for z, x, y, zz in asym]
        doc = load("fort.34", "\n".join(lines) + "\n")
        mol = doc.frames[0].molecule
        self.assertEqual(len(mol), 16)
        self.assertEqual(sorted(set(mol.symbols)), ["C", "H", "N", "O"])
        self.assertEqual(mol.symbols.count("H"), 8)
        self.assertGreater(min_distance(mol), 0.9)


# ---------------------------------------------------------------- Molden

class TestMolden(SampleCase):
    def test_rasscf_molden(self):
        doc = self.load("Molden", "test.rasscf.molden", fmt="molden", frames=1, atoms=2)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols, ["Cu", "H"])
        self.assertAlmostEqual(dist(mol, 0, 1), 2.76466932 * 0.529177210903, places=6)

    def test_geoconv_geometries(self):
        text = """[Molden Format]
[GEOCONV]
energy
 -1.10
 -1.15
max-force
 0.1
 0.01
[GEOMETRIES] (XYZ)
2
step 1
H 0 0 0
H 0 0 0.80
2
step 2
H 0 0 0
H 0 0 0.74
[Atoms] Angs
H 1 1 0 0 0
H 2 1 0 0 0.74
[FR-COORD]
H 0 0 0
H 0 0 1.4
"""
        doc = load("h2.molden", text)
        self.assertEqual(doc.format, "molden")
        self.assertEqual(len(doc.frames), 2)
        self.assertEqual([f.energy for f in doc.frames], [-1.10, -1.15])
        self.assertAlmostEqual(dist(doc.frames[-1].molecule, 0, 1), 0.74)


# ---------------------------------------------------------------- MDL / MOL2

class TestMdl(SampleCase):
    def test_v2000_old_counts_line(self):
        doc = self.load("MDL", "Complex_1_100K.mol", fmt="mdl", frames=1, atoms=79)
        mol = doc.frames[0].molecule
        self.assertEqual(len(mol.forced_bonds), 90)
        self.assertIn("Fe", mol.symbols)
        self.assertAlmostEqual(dist(mol, 0, 1), math.dist((1.4144, -3.1327, 2.9200), (0.8552, -2.0439, 4.0025)))

    def test_v2000(self):
        doc = self.load("MDL", "TPP.mol", fmt="mdl", atoms=78)
        self.assertEqual(len(doc.frames[0].molecule.forced_bonds), 86)

    def test_v3000(self):
        doc = self.load("MDL", "mdl3000.mol", fmt="mdl", atoms=42)
        mol = doc.frames[0].molecule
        self.assertEqual(len(mol.forced_bonds), 45)
        self.assertEqual(mol.symbols[22], "Cl")

    def test_mol2(self):
        doc = self.load("MDL", "Complex_1_100K.mol2", fmt="mol2", atoms=79)
        mol = doc.frames[0].molecule
        self.assertEqual(len(mol.forced_bonds), 90)
        self.assertEqual(mol.symbols[3], "Fe")

    def test_sdf_multi_record_with_energy(self):
        doc = self.load("SDF", "II_Conf.sdf", fmt="mdl", frames=3, atoms=20)
        self.assertAlmostEqual(doc.frames[0].energy * KCAL, -2955.747518951212, places=6)

    def test_sdf_jaguar_energy(self):
        doc = self.load("SDF", "test-ir-raman_1_1.sdf", fmt="mdl", frames=1, atoms=14)
        self.assertAlmostEqual(doc.frames[0].energy, -343.549837765619, places=9)

    def test_sdf_gaussview(self):
        self.load("SDF", "LCA_NBO_charges.sdf", fmt="mdl", frames=1, atoms=67)

    def test_mol2_types(self):
        text = """@<TRIPOS>MOLECULE
water
3 2
SMALL
NO_CHARGES

@<TRIPOS>ATOM
1 OW 0.0 0.0 0.0 O.3 1 WAT 0.0
2 HW1 0.96 0.0 0.0 H 1 WAT 0.0
3 HW2 -0.24 0.93 0.0 H 1 WAT 0.0
@<TRIPOS>BOND
1 1 2 1
2 1 3 1
"""
        mol = load("w.mol2", text).frames[0].molecule
        self.assertEqual(mol.symbols, ["O", "H", "H"])
        self.assertEqual(mol.forced_bonds, {(0, 1), (0, 2)})

    def test_dalton_mol_not_claimed(self):
        folder = need(sample("Dalton"))
        reader = next(r for r in formats.READERS if r.key == "mdl")
        found = 0
        for dp, _, fn in os.walk(folder):
            for f in fn:
                if f.lower().endswith(".mol"):
                    with open(os.path.join(dp, f), encoding="utf-8", errors="replace") as fh:
                        self.assertEqual(reader.detect(fh.read(), f), 0, f)
                    found += 1
        self.assertGreater(found, 0)

    def test_moldraw_mol_raises_value_error(self):
        folder = need(sample("MolDraw"))
        from qcview.formats.mdl import parse_mdl
        for f in os.listdir(folder):
            with open(os.path.join(folder, f), encoding="utf-8", errors="replace") as fh:
                with self.assertRaises(ValueError):
                    parse_mdl(fh.read(), f)


# ---------------------------------------------------------------- PDB

class TestPdb(SampleCase):
    def test_crambin(self):
        doc = self.load("PDB", "Pdb1crn.ent", fmt="pdb", frames=1, atoms=327)
        mol = doc.frames[0].molecule
        self.assertCell(mol, 40.96, 18.65, 22.52, 90, 90.77, 90)
        self.assertEqual(mol.symbols.count("S"), 6)
        self.assertEqual(mol.symbols[1], "C")  # CA = alpha carbon, not calcium
        self.assertIn((19, 281), mol.forced_bonds)  # CONECT 20 282 (disulfide)
        self.assertEqual(len(mol.forced_bonds), 9)
        self.assertAlmostEqual(dist(mol, 19, 281), 2.0, delta=0.1)

    def test_models_and_elements(self):
        text = """MODEL        1
HETATM    1 FE   HEM A   1       0.000   0.000   0.000  1.00  0.00
HETATM    2 CL1  LIG A   2       2.200   0.000   0.000  1.00  0.00
ATOM      3 HG12 VAL A   3       0.000   2.000   0.000  1.00  0.00
ATOM      4  CA  VAL A   3       0.000   3.000   0.000  1.00  0.00           C
ENDMDL
MODEL        2
HETATM    1 FE   HEM A   1       0.000   0.000   0.100  1.00  0.00
HETATM    2 CL1  LIG A   2       2.300   0.000   0.000  1.00  0.00
ATOM      3 HG12 VAL A   3       0.000   2.000   0.000  1.00  0.00
ATOM      4  CA  VAL A   3       0.000   3.000   0.000  1.00  0.00           C
ENDMDL
CONECT    1    2
END
"""
        doc = load("x.pdb", text)
        self.assertEqual(len(doc.frames), 2)
        self.assertEqual(doc.frames[0].molecule.symbols, ["Fe", "Cl", "H", "C"])
        self.assertEqual(doc.frames[1].molecule.forced_bonds, {(0, 1)})
        self.assertIsNone(doc.frames[0].molecule.cell)


# ---------------------------------------------------------------- CIF

CIF_EXPECT = {  # file: (atoms in the cell, a, b, c)
    "Diamond.cif": (8, 3.5625, 3.5625, 3.5625),
    "nacl.cif": (8, 5.4533, 5.4533, 5.4533),
    "Iron.cif": (2, 2.87, 2.87, 2.87),
    "ZnO.cif": (4, 3.2488, 3.2488, 5.2054),
    "ABW.cif": (24, 9.873, 5.254, 8.77),
    "409686.cif": (20, 6.62, 7.4058, 9.9002),
    "graphene.cif": (2, 2.46, 2.46, None),
    "wm6029.cif": (148, 57.334, 7.910, 10.199),
}
DISORDERED = {"BOYD30_revised.CIF", "volaschioite.cif"}


class TestCif(SampleCase):
    def test_all_cif_samples(self):
        folder = need(sample("CIF"))
        for f in sorted(os.listdir(folder)):
            with self.subTest(f):
                doc = load_path(os.path.join(folder, f))
                self.assertEqual(doc.format, "cif")
                mol = doc.frames[0].molecule
                self.assertIsNotNone(mol.cell)
                if f not in DISORDERED:
                    self.assertGreater(min_distance(mol), 0.5)
                if f in CIF_EXPECT:
                    n, a, b, c = CIF_EXPECT[f]
                    self.assertEqual(len(mol), n)
                    self.assertCell(mol, a, b, c, places=3)

    def test_diamond_expansion(self):
        mol = self.load("CIF", "Diamond.cif", fmt="cif", atoms=8).frames[0].molecule
        self.assertEqual(set(mol.symbols), {"C"})
        self.assertAlmostEqual(min_distance(mol), 3.5625 * math.sqrt(3) / 4, places=4)

    def test_nacl(self):
        mol = self.load("CIF", "nacl.cif", atoms=8).frames[0].molecule
        self.assertEqual(mol.symbols.count("Na"), 4)
        self.assertAlmostEqual(bond_length(mol, "Na", "Cl"), 5.4533 / 2, places=4)

    def test_triclinic_and_global_blocks(self):
        mol = self.load("CIF", "triclinic_issue.cif").frames[0].molecule
        self.assertCell(mol, 6.9882, 7.417, 13.233, places=3)

    def test_synthetic_quotes_uncertainty_and_symop_variants(self):
        text = """data_test
_cell_length_a 4.0(1)
_cell_length_b 4.0
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
'x, y, z'
'-x+1/2, -y+1/2, z'
"x+1/2,y+1/2,z+0.0"
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe1A Fe3+ 0.1234(5) 0.0 0.0
O2 'O2-' 0.25 0.25 0.5
"""
        doc = load("t.cif", text)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols.count("Fe"), 3)  # one image per listed operation
        self.assertEqual(mol.symbols.count("O"), 2)   # special position: 2 images coincide
        self.assertAlmostEqual(mol.coords[0][0], 0.1234 * 4.0)

    def test_symop_parser(self):
        rot, t = parse_symop("1/4-y, x+1/2, -z+0.75")
        self.assertEqual(rot, [[0, -1, 0], [1, 0, 0], [0, 0, -1]])
        self.assertEqual(t, [0.25, 0.5, 0.75])

    def test_expand_wraps_and_dedupes(self):
        cell = [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
        ops = [parse_symop("x,y,z"), parse_symop("-x,-y,-z")]
        syms, fr, _ = expand_symmetry(["C", "C"], [[0, 0, 0], [0.99999, 0.5, 0.5]], ops, cell)
        self.assertEqual(len(syms), 2)  # (0.99999,.5,.5) and its inverse image coincide across the boundary
        for f in fr:
            self.assertTrue(all(0 <= x < 1 for x in f))


# ---------------------------------------------------------------- misc formats

class TestMisc(SampleCase):
    def test_gro_large(self):
        doc = self.load("GROMACS", "trr", "final_config.gro", fmt="gro", frames=1, atoms=20514)
        mol = doc.frames[0].molecule
        self.assertCell(mol, 82.1333, 82.1333, 82.1333, 90, 90, 90)
        self.assertEqual(mol.symbols.count("Na"), 26)
        self.assertNotIn("X", mol.symbols)

    def test_gro_lidocaine(self):
        doc = self.load("GROMACS", "xtc", "run.gro", fmt="gro", atoms=6183)
        mol = doc.frames[0].molecule
        self.assertEqual(mol.symbols[0], "H")
        self.assertEqual(mol.symbols.count("N"), 2)
        self.assertAlmostEqual(mol.coords[0][0], 31.01, places=6)

    def test_gro_multi_frame_triclinic(self):
        text = ("t= 1.0\n 2\n    1SOL     OW    1   0.100   0.100   0.100\n"
                "    1SOL    HW1    2   0.196   0.100   0.100\n 2.0 2.0 2.0 0 0 0.5 0 0.5 0.5\n"
                "t= 2.0\n 2\n    1SOL     OW    1   0.100   0.100   0.100\n"
                "    1SOL    HW1    2   0.200   0.100   0.100\n 2.0 2.0 2.0\n")
        doc = load("w.gro", text)
        self.assertEqual(len(doc.frames), 2)
        self.assertEqual(doc.frames[0].molecule.cell[1], [5.0, 20.0, 0.0])
        self.assertAlmostEqual(dist(doc.frames[0].molecule, 0, 1), 0.96)

    def test_hin(self):
        doc = self.load("HyperChem", "Aspirin.hin", fmt="hin", atoms=21)
        mol = doc.frames[0].molecule
        self.assertEqual(len(mol.forced_bonds), 21)
        self.assertEqual(mol.symbols.count("O"), 4)
        for f in ("Anthrace.hin", "Glucose.hin", "Riboflav.hin"):
            self.load("HyperChem", f, fmt="hin")

    def test_tinker(self):
        doc = self.load("Tinker", "C7H14O6.tnk", fmt="tinker", atoms=27)
        mol = doc.frames[0].molecule
        self.assertIn((0, 4), mol.forced_bonds)
        self.assertTrue(any("31" in w for w in doc.warnings))

    def test_shelx_ins_and_res(self):
        for f in ("shellx.ins", "shellx.res"):
            doc = self.load("Shellx", f, fmt="shelx", atoms=152)  # 19 atoms x 8 (Pbca)
            mol = doc.frames[0].molecule
            self.assertCell(mol, 7.2936, 14.2829, 14.5231, places=4)
            self.assertEqual(mol.symbols.count("Cl"), 8)
            self.assertNotIn("X", mol.symbols)  # Q peaks of the .res are ignored

    def test_plain_coordinates(self):
        doc = self.load("Structures", "C60.xyz", fmt="coords", frames=1, atoms=60)
        self.assertEqual(set(doc.frames[0].molecule.symbols), {"C"})
        self.load("Structures", "C540.xyz", fmt="coords", atoms=540)
        self.load("MultXYZ", "benmerge.trj", fmt="coords", frames=9)
        self.load("MultXYZ", "simple.xyz", fmt="coords", frames=8)

    def test_standard_xyz_still_xyz(self):
        for f in ("abenz.xyz", "caffeine.xyz"):
            self.assertEqual(load_path(need(sample("MultXYZ", f))).format, "xyz")

    def test_structures_folder(self):
        folder = need(sample("Structures"))
        for f in sorted(os.listdir(folder)):
            with self.subTest(f):
                doc = load_path(os.path.join(folder, f))
                self.assertGreater(min_distance(doc.frames[0].molecule), 0.5)


class TestCrossCheck(unittest.TestCase):
    def test_orca_output_not_claimed(self):
        self.assertEqual(load_path(need(sample("ORCA", "Hess", "carb.out"))).format, "orca-out")

    def test_binary_gromacs_rejected(self):
        path = need(sample("GROMACS", "xtc", "run.xtc"))
        with self.assertRaises(ValueError):
            load_path(path)


if __name__ == "__main__":
    unittest.main()
