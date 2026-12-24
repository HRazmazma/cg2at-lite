"""The carbonyl of a model with N, CA, C and O beads is left where the build put it.

finalise_novo_atomistic turns each O onto the normal of a plane of the CG backbone and shifts C and N along it, because
a model with one backbone bead says nothing about the carbonyl. In the high-resolution Martini 3 protein model the O has
its own bead, and the same step turned it out of the peptide plane. No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_carbonyl_')
FRAGMENTS = os.path.join(ROOT, 'src', 'cg2at_lite', 'fragments')
LENGTH = 6


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def place(a, b, c, bond, angle, dihedral):
    """the point at this bond length from c, angle b-c-x and dihedral a-b-c-x (degrees)"""
    angle, dihedral = np.radians([angle, dihedral])
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    return c + bond * (-np.cos(angle) * bc + np.sin(angle) * (np.cos(dihedral) * np.cross(n, bc)
                                                              + np.sin(dihedral) * n))


def helix():
    """N, CA, C and O of an ideal alpha helix with planar trans peptides"""
    n, ca, c = np.array([0, 0, 0.]), np.array([1.46, 0, 0]), np.array([2.0, 1.42, 0])
    residues = []
    for _ in range(LENGTH):
        next_n = place(n, ca, c, 1.33, 116.5, -47.0)
        residues.append({'N': n, 'CA': ca, 'C': c, 'O': place(n, ca, c, 1.23, 120.5, 133.0)})
        next_ca = place(ca, c, next_n, 1.46, 121.5, 180.0)
        n, ca, c = next_n, next_ca, place(c, next_n, next_ca, 1.52, 111.0, -57.0)
    return residues


class TestExplicitCarbonyl(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # g_var reads the command line when it is first imported
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'cg.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import at_mod_p, g_var, gen
        cls.at_mod_p, cls.g_var, cls.gen = at_mod_p, g_var, gen

    @classmethod
    def tearDownClass(cls):
        # drop the package so another test module importing it reads its own command line
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)

    def finalise(self, library, beads):
        """largest move of a backbone atom, and largest distance of an O from its peptide plane, after the step"""
        g_var = self.g_var
        g_var.working_dir = tempfile.mkdtemp(dir=TMP) + os.sep
        os.mkdir(g_var.working_dir + 'PROTEIN')
        g_var.p_residues, g_var.mod_residues, g_var.o_residues, g_var.res_top = ['ALA'], [], [], {}
        self.gen.get_fragment_topology('ALA', os.path.join(FRAGMENTS, library, 'protein', 'ALA', 'ALA.pdb'))
        start = helix()
        g_var.cg_residues = {'PROTEIN': {
            r: {bead: {'coord': atoms[beads[bead]].copy(), 'residue_name': 'ALA'} for bead in beads}
            for r, atoms in enumerate(start)}}
        built = {0: {r: {i: {'atom': name, 'res_type': 'ALA', 'resid': r, 'coord': xyz.copy()}
                         for i, (name, xyz) in enumerate(atoms.items(), 1)} for r, atoms in enumerate(start)}}
        done = self.at_mod_p.finalise_novo_atomistic(built, 'PROTEIN')[0]
        after = [{a['atom']: a['coord'] for a in done[r].values()} for r in range(LENGTH)]
        moved = max(np.linalg.norm(after[r][name] - start[r][name]) for r in range(LENGTH) for name in start[r])
        off_plane = []
        for r in range(LENGTH - 1):
            c = after[r]['C']
            normal = np.cross(after[r]['CA'] - c, after[r + 1]['N'] - c)
            off_plane.append(abs(np.dot(after[r]['O'] - c, normal / np.linalg.norm(normal))))
        return moved, max(off_plane)

    def test_high_resolution_carbonyl_stays_in_the_peptide_plane(self):
        moved, off_plane = self.finalise('martini_3-2_nextgen_protein_charmm36',
                                         {'N': 'N', 'CA': 'CA', 'C': 'C', 'O': 'O'})
        self.assertLess(off_plane, 0.01)
        self.assertLess(moved, 1e-6)

    def test_single_backbone_bead_still_gets_its_carbonyl_from_the_trace(self):
        moved, _ = self.finalise('martini_3-0_charmm36', {'BB': 'CA'})
        self.assertGreater(moved, 0.3)


if __name__ == '__main__':
    unittest.main()
