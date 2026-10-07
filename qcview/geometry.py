"""Molecule model: bonds, measurements and geometry edits (pure Python, no numpy)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

from .elements import covalent_radius, is_element

BOND_TOLERANCE = 0.4  # Angstrom added to the sum of covalent radii


class GeometryError(ValueError):
    """Raised when a requested edit cannot be applied."""


# ---------------------------------------------------------------- vectors

def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def scale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    if n < 1e-12:
        raise GeometryError("zero-length vector")
    return scale(a, 1.0 / n)


def any_perpendicular(v):
    """A unit vector perpendicular to v."""
    trial = [1.0, 0.0, 0.0] if abs(v[0]) < 0.9 * norm(v) else [0.0, 1.0, 0.0]
    return unit(cross(v, trial))


def rotate_about(point, origin, axis, angle_rad):
    """Rotate point around the line through origin along unit axis (Rodrigues)."""
    v = sub(point, origin)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rotated = add(add(scale(v, c), scale(cross(axis, v), s)), scale(axis, dot(axis, v) * (1 - c)))
    return add(rotated, origin)


# ---------------------------------------------------------------- measurements

def distance(p1, p2):
    return norm(sub(p1, p2))


def angle(p1, p2, p3):
    """Angle p1-p2-p3 in degrees."""
    a, b = sub(p1, p2), sub(p3, p2)
    return math.degrees(math.atan2(norm(cross(a, b)), dot(a, b)))


def dihedral(p1, p2, p3, p4):
    """Dihedral p1-p2-p3-p4 in degrees, range (-180, 180] (IUPAC sign convention)."""
    b1, b2, b3 = sub(p2, p1), sub(p3, p2), sub(p4, p3)
    n1, n2 = cross(b1, b2), cross(b2, b3)
    m1 = cross(n1, unit(b2))
    # positive when, viewed along p2->p3, p1 turns clockwise onto p4
    d = -math.degrees(math.atan2(dot(m1, n2), dot(n1, n2)))
    return 180.0 if d <= -180.0 + 1e-9 else d


# ---------------------------------------------------------------- molecule

def _pair(i, j):
    return (i, j) if i < j else (j, i)


@dataclass
class Molecule:
    symbols: list
    coords: list  # list of [x, y, z] in Angstrom
    forced_bonds: set = field(default_factory=set)   # pairs bonded regardless of distance
    removed_bonds: set = field(default_factory=set)  # pairs never bonded
    cell: list | None = None  # periodic lattice vectors [a, b, c] (rows, Angstrom), if any

    def __post_init__(self):
        if len(self.symbols) != len(self.coords):
            raise ValueError("symbols and coords differ in length")
        self.coords = [[float(c) for c in xyz] for xyz in self.coords]

    def __len__(self):
        return len(self.symbols)

    def copy(self) -> "Molecule":
        return copy.deepcopy(self)

    def label(self, i) -> str:
        """1-based label such as C3, as Chemcraft and ORCA users expect."""
        return f"{self.symbols[i]}{i + 1}"

    def _check(self, *idx):
        for i in idx:
            if not 0 <= i < len(self):
                raise GeometryError(f"atom index {i + 1} out of range")
        if len(set(idx)) != len(idx):
            raise GeometryError("atoms must be distinct")

    # ---- bonds
    def bonds(self) -> list:
        """Sorted list of bonded pairs (i, j), i < j, using a cell grid."""
        n = len(self)
        radii = [covalent_radius(s) for s in self.symbols]
        cutoff = 2 * max(radii, default=0) + BOND_TOLERANCE
        cell = max(cutoff, 0.5)
        grid = {}
        for i, (x, y, z) in enumerate(self.coords):
            grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell)),
                             int(math.floor(z / cell))), []).append(i)
        found = set()
        for (cx, cy, cz), members in grid.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        others = grid.get((cx + dx, cy + dy, cz + dz))
                        if not others:
                            continue
                        for i in members:
                            if radii[i] == 0:
                                continue
                            for j in others:
                                if j <= i or radii[j] == 0:
                                    continue
                                d = distance(self.coords[i], self.coords[j])
                                if 0.1 < d <= radii[i] + radii[j] + BOND_TOLERANCE:
                                    found.add((i, j))
        found -= self.removed_bonds
        found |= {p for p in self.forced_bonds if p[0] < n and p[1] < n}
        return sorted(found)

    def neighbors(self) -> list:
        nb = [[] for _ in range(len(self))]
        for i, j in self.bonds():
            nb[i].append(j)
            nb[j].append(i)
        return nb

    def toggle_bond(self, i, j) -> bool:
        """Add the bond if absent, remove it if present. Returns True if now bonded."""
        self._check(i, j)
        p = _pair(i, j)
        if p in self.bonds():
            self.forced_bonds.discard(p)
            self.removed_bonds.add(p)
            return False
        self.removed_bonds.discard(p)
        self.forced_bonds.add(p)
        return True

    def side(self, fixed, start):
        """Atoms reachable from `start` without passing through `fixed`.

        Returns None if `fixed` is reachable anyway (the two are in a ring)."""
        nb = self.neighbors()
        seen = {start}
        stack = [start]
        while stack:
            a = stack.pop()
            for b in nb[a]:
                if a == start and b == fixed:
                    continue  # cut the direct start-fixed bond
                if b == fixed:
                    return None
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        return seen

    def _moving(self, fixed, start, mode):
        if mode == "atom":
            return {start}
        if mode != "fragment":
            raise GeometryError(f"unknown move mode {mode!r}")
        group = self.side(fixed, start)
        if group is None:
            raise GeometryError(
                f"{self.label(fixed)} and {self.label(start)} are also connected through other "
                "atoms (a ring), so the fragment cannot be moved on its own; use 'move atom only'")
        return group

    # ---- measurements
    def measure(self, idx):
        """Distance (2 atoms), angle (3) or dihedral (4) for 0-based indices."""
        self._check(*idx)
        p = [self.coords[i] for i in idx]
        if len(idx) == 2:
            return distance(*p)
        if len(idx) == 3:
            return angle(*p)
        if len(idx) == 4:
            return dihedral(*p)
        raise GeometryError("select 2, 3 or 4 atoms")

    def bond_table(self):
        return [(i, j, distance(self.coords[i], self.coords[j])) for i, j in self.bonds()]

    def angle_table(self):
        nb = self.neighbors()
        rows = []
        for j in range(len(self)):
            others = sorted(nb[j])
            for a in range(len(others)):
                for b in range(a + 1, len(others)):
                    i, k = others[a], others[b]
                    rows.append((i, j, k, angle(self.coords[i], self.coords[j], self.coords[k])))
        return rows

    def _smaller_side(self, a_fixed, a_start, b_fixed, b_start, mode, keep_still):
        """Pick which end moves: in fragment mode the smaller of the two sides.

        Returns (moving_atoms, sign) where sign is +1 for the b side and -1 for the a side.
        In atom mode only b_start moves."""
        if mode == "atom":
            return {b_start}, 1
        if mode != "fragment":
            raise GeometryError(f"unknown move mode {mode!r}")
        b_side = self.side(b_fixed, b_start)
        a_side = self.side(a_fixed, a_start)
        options = []
        if b_side is not None and not (b_side & keep_still["b"]):
            options.append((len(b_side), 0, b_side, 1))
        if a_side is not None and not (a_side & keep_still["a"]):
            options.append((len(a_side), 1, a_side, -1))
        if not options:
            raise GeometryError(
                "these atoms are also connected through other atoms (a ring), so no fragment "
                "can move on its own; use 'move last atom only'")
        _, _, moving, sign = min(options, key=lambda o: o[:2])
        return moving, sign

    # ---- internal-coordinate edits
    def set_distance(self, i, j, value, mode="fragment"):
        """Make r(i,j) = value by moving the smaller fragment (or only atom j) along the i-j line."""
        self._check(i, j)
        if value <= 0:
            raise GeometryError("distance must be positive")
        moving, sign = self._smaller_side(j, i, i, j, mode, {"a": {j}, "b": {i}})
        direction = unit(sub(self.coords[j], self.coords[i]))
        shift = scale(direction, sign * (value - self.measure([i, j])))
        for a in moving:
            self.coords[a] = add(self.coords[a], shift)

    def set_angle(self, i, j, k, value, mode="fragment"):
        """Make angle(i,j,k) = value by rotating about j the smaller end (i or k side)."""
        self._check(i, j, k)
        if not 0 < value <= 180:
            raise GeometryError("angle must be in (0, 180] degrees")
        moving, sign = self._smaller_side(j, i, j, k, mode, {"a": {k}, "b": {i}})
        a, b = sub(self.coords[i], self.coords[j]), sub(self.coords[k], self.coords[j])
        axis = cross(a, b)
        axis = unit(axis) if norm(axis) > 1e-6 else any_perpendicular(b)
        delta = sign * math.radians(value - self.measure([i, j, k]))
        origin = self.coords[j]
        for m in moving:
            self.coords[m] = rotate_about(self.coords[m], origin, axis, delta)

    def set_dihedral(self, i, j, k, l, value, mode="fragment"):
        """Make dihedral(i,j,k,l) = value by rotating about the j-k axis.

        Fragment mode turns the smaller side of the j-k bond; atom mode turns only l."""
        self._check(i, j, k, l)
        if mode == "fragment":
            moving, sign = self._smaller_side(k, j, j, k, mode, {"a": {l}, "b": {i}})
        else:
            moving, sign = {l}, 1
        axis = unit(sub(self.coords[k], self.coords[j]))
        target = (value + 180.0) % 360.0 - 180.0
        delta = sign * math.radians(target - self.measure([i, j, k, l]))
        origin = self.coords[j]
        for m in moving:
            if m in (j, k):
                continue
            self.coords[m] = rotate_about(self.coords[m], origin, axis, delta)

    # ---- atom edits
    def set_position(self, i, xyz):
        self._check(i)
        self.coords[i] = [float(c) for c in xyz]

    def set_element(self, i, symbol):
        self._check(i)
        if not is_element(symbol):
            raise GeometryError(f"unknown element {symbol!r}")
        self.symbols[i] = symbol

    def delete_atoms(self, indices):
        self._check(*indices)
        gone = set(indices)
        new_index, keep = {}, []
        for a in range(len(self)):
            if a not in gone:
                new_index[a] = len(keep)
                keep.append(a)

        def remap(pairs):
            return {_pair(new_index[a], new_index[b]) for a, b in pairs
                    if a in new_index and b in new_index}

        self.symbols = [self.symbols[a] for a in keep]
        self.coords = [self.coords[a] for a in keep]
        self.forced_bonds = remap(self.forced_bonds)
        self.removed_bonds = remap(self.removed_bonds)

    def add_atom(self, symbol, attach_to=None, bond_length=None):
        """Append an atom; if attach_to is given, place it pointing away from that atom's bonds."""
        if not is_element(symbol):
            raise GeometryError(f"unknown element {symbol!r}")
        if attach_to is None:
            pos = [0.0, 0.0, 0.0]
            if len(self):
                pos = scale([sum(c[d] for c in self.coords) for d in range(3)], 1 / len(self))
                pos[0] += 2.0
        else:
            self._check(attach_to)
            if bond_length is None:
                bond_length = covalent_radius(self.symbols[attach_to]) + covalent_radius(symbol)
            direction = self._free_direction(attach_to)
            pos = add(self.coords[attach_to], scale(direction, bond_length))
        self.symbols.append(symbol)
        self.coords.append(pos)
        if attach_to is not None:
            self.forced_bonds.add(_pair(attach_to, len(self) - 1))
        return len(self) - 1

    def _free_direction(self, atom):
        """Unit vector pointing away from the atom's existing bonds."""
        centre = self.coords[atom]
        vecs = [unit(sub(self.coords[b], centre)) for b in self.neighbors()[atom]]
        total = [sum(v[d] for v in vecs) for d in range(3)]
        if not vecs:
            return [1.0, 0.0, 0.0]
        if norm(total) > 1e-3:
            return unit(scale(total, -1))
        if len(vecs) == 2:  # linear: go perpendicular
            return any_perpendicular(vecs[0])
        normal = cross(vecs[0], vecs[1])  # planar or symmetric: go out of the plane
        return unit(normal) if norm(normal) > 1e-3 else any_perpendicular(vecs[0])

    def center(self):
        """Translate so the geometric centre is at the origin."""
        if not len(self):
            return
        c = [sum(p[d] for p in self.coords) / len(self) for d in range(3)]
        self.coords = [sub(p, c) for p in self.coords]

    # ---- fragments
    def component(self, atom):
        """All atoms connected to `atom` through bonds (its molecule/piece)."""
        self._check(atom)
        nb = self.neighbors()
        seen, stack = {atom}, [atom]
        while stack:
            for b in nb[stack.pop()]:
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        return seen

    def set_positions(self, indices, coords):
        """Move several atoms at once (used after dragging a fragment with the mouse)."""
        if len(indices) != len(coords):
            raise GeometryError("one coordinate triple per atom is required")
        self._check(*indices)
        for i, xyz in zip(indices, coords):
            if len(xyz) != 3 or not all(math.isfinite(float(v)) for v in xyz):
                raise GeometryError("coordinates must be three finite numbers")
            self.coords[i] = [float(v) for v in xyz]

    def add_group(self, key, target):
        """Attach a functional group from GROUPS.

        If `target` is a terminal atom (one bond) it is replaced by the group, keeping the bond
        direction; otherwise the group is bonded to `target` in its free direction.
        Returns the indices of the new atoms (anchor first)."""
        if key not in GROUPS:
            raise GeometryError(f"unknown group {key!r}")
        self._check(target)
        nb = self.neighbors()
        if len(nb[target]) == 1:
            parent = nb[target][0]
            direction = unit(sub(self.coords[target], self.coords[parent]))
            self.delete_atoms([target])
            if parent > target:
                parent -= 1
        else:
            parent = target
            direction = self._free_direction(parent)
        atoms = GROUPS[key]["atoms"]
        anchor_symbol = atoms[0][0]
        length = covalent_radius(self.symbols[parent]) + covalent_radius(anchor_symbol)
        # local frame: x along parent->anchor; y toward another neighbour of the parent so the
        # group's reference dihedral of 180 deg puts substituents staggered/anti to it
        others = [b for b in self.neighbors()[parent]]
        e2 = None
        for b in others:
            v = sub(self.coords[b], self.coords[parent])
            perp = sub(v, scale(direction, dot(v, direction)))
            if norm(perp) > 1e-3:
                e2 = unit(perp)
                break
        if e2 is None:
            e2 = any_perpendicular(direction)
        e3 = cross(direction, e2)
        origin = add(self.coords[parent], scale(direction, length))
        first = len(self)
        for sym, local in zip((a[0] for a in atoms), _group_local_coords(key)):
            world = add(origin, add(add(scale(direction, local[0]), scale(e2, local[1])),
                                    scale(e3, local[2])))
            self.symbols.append(sym)
            self.coords.append(world)
        self.forced_bonds.add(_pair(parent, first))
        return list(range(first, len(self)))


# ---------------------------------------------------------------- group library

def place(a, b, c, r, theta_deg, phi_deg):
    """Position of atom d with |cd| = r, angle(b,c,d) = theta, dihedral(a,b,c,d) = phi (NeRF)."""
    bc = unit(sub(c, b))
    n = cross(sub(b, a), bc)
    n = unit(n) if norm(n) > 1e-9 else any_perpendicular(bc)
    m = cross(n, bc)
    th, ph = math.radians(theta_deg), math.radians(phi_deg)
    d2 = [-r * math.cos(th), r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph)]
    return add(c, add(add(scale(bc, d2[0]), scale(m, d2[1])), scale(n, d2[2])))


TET = 109.4712
# Each atom: (symbol, bonded_to, r, angle_ref, angle, dihedral_ref, dihedral). References are
# indices into the group's atom list, or "P" (the parent atom) / "R" (a reference direction).
# The anchor (index 0) sits on the parent's free direction; "R" lies along the local +y axis.
GROUPS = {
    "H":    {"label": "H",              "atoms": [("H",)]},
    "F":    {"label": "F",              "atoms": [("F",)]},
    "Cl":   {"label": "Cl",             "atoms": [("Cl",)]},
    "Br":   {"label": "Br",             "atoms": [("Br",)]},
    "I":    {"label": "I",              "atoms": [("I",)]},
    "CH3":  {"label": "Methyl  –CH3",   "atoms": [
        ("C",), ("H", 0, 1.09, "P", TET, "R", 180), ("H", 0, 1.09, "P", TET, "R", 60),
        ("H", 0, 1.09, "P", TET, "R", -60)]},
    "Et":   {"label": "Ethyl  –C2H5",   "atoms": [
        ("C",), ("C", 0, 1.53, "P", TET, "R", 180), ("H", 0, 1.09, "P", TET, "R", 60),
        ("H", 0, 1.09, "P", TET, "R", -60), ("H", 1, 1.09, 0, TET, "P", 180),
        ("H", 1, 1.09, 0, TET, "P", 60), ("H", 1, 1.09, 0, TET, "P", -60)]},
    "tBu":  {"label": "tert-Butyl  –C(CH3)3", "atoms": [
        ("C",), ("C", 0, 1.53, "P", TET, "R", 180), ("C", 0, 1.53, "P", TET, "R", 60),
        ("C", 0, 1.53, "P", TET, "R", -60)]
        + [("H", k, 1.09, 0, TET, "P", d) for k in (1, 2, 3) for d in (180, 60, -60)]},
    "CF3":  {"label": "Trifluoromethyl  –CF3", "atoms": [
        ("C",), ("F", 0, 1.34, "P", TET, "R", 180), ("F", 0, 1.34, "P", TET, "R", 60),
        ("F", 0, 1.34, "P", TET, "R", -60)]},
    "OH":   {"label": "Hydroxyl  –OH",  "atoms": [("O",), ("H", 0, 0.96, "P", 108.5, "R", 180)]},
    "OMe":  {"label": "Methoxy  –OCH3", "atoms": [
        ("O",), ("C", 0, 1.42, "P", 117.0, "R", 180), ("H", 1, 1.09, 0, TET, "P", 180),
        ("H", 1, 1.09, 0, TET, "P", 60), ("H", 1, 1.09, 0, TET, "P", -60)]},
    "SH":   {"label": "Thiol  –SH",     "atoms": [("S",), ("H", 0, 1.34, "P", 96.0, "R", 180)]},
    "NH2":  {"label": "Amino  –NH2",    "atoms": [
        ("N",), ("H", 0, 1.01, "P", 110.0, "R", 120), ("H", 0, 1.01, "P", 110.0, "R", -120)]},
    "NO2":  {"label": "Nitro  –NO2",    "atoms": [
        ("N",), ("O", 0, 1.22, "P", 117.5, "R", 0), ("O", 0, 1.22, "P", 117.5, "R", 180)]},
    "CN":   {"label": "Cyano  –C≡N",    "atoms": [("C",), ("N", 0, 1.16, "P", 180.0, "R", 0)]},
    "CHO":  {"label": "Formyl  –CHO",   "atoms": [
        ("C",), ("O", 0, 1.21, "P", 124.0, "R", 0), ("H", 0, 1.11, "P", 115.0, "R", 180)]},
    "COOH": {"label": "Carboxyl  –COOH", "atoms": [
        ("C",), ("O", 0, 1.21, "P", 124.0, "R", 0), ("O", 0, 1.35, "P", 112.0, "R", 180),
        ("H", 2, 0.97, 0, 106.0, "P", 180)]},
    "Ph":   {"label": "Phenyl  –C6H5",  "atoms": [
        ("C",), ("C", 0, 1.39, "P", 120.0, "R", 0), ("C", 0, 1.39, "P", 120.0, "R", 180),
        ("C", 1, 1.39, 0, 120.0, "P", 180), ("C", 2, 1.39, 0, 120.0, "P", 180),
        ("C", 3, 1.39, 1, 120.0, 0, 0),
        ("H", 1, 1.08, 0, 120.0, "P", 0), ("H", 2, 1.08, 0, 120.0, "P", 0),
        ("H", 3, 1.08, 1, 120.0, 0, 180), ("H", 4, 1.08, 2, 120.0, 0, 180),
        ("H", 5, 1.08, 3, 120.0, 1, 180)]},
}


def _group_local_coords(key):
    """Coordinates of a group in its local frame: anchor at the origin, parent along -x."""
    refs = {"P": [-1.0, 0.0, 0.0], "R": [-1.0, 1.0, 0.0]}
    out = []
    for spec in GROUPS[key]["atoms"]:
        if len(spec) == 1:
            out.append([0.0, 0.0, 0.0])
            continue
        _, c, r, b, theta, a, phi = spec
        get = lambda k: refs[k] if isinstance(k, str) else out[k]  # noqa: E731
        out.append(place(get(a), get(b), get(c), r, theta, phi))
    return out
