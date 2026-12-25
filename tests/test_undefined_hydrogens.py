"""A hydrogen that pdb2gmx could not place (nan) is put beside its heavy atom.

pdb2gmx takes the direction of a hydrogen from the heavy atoms around it. A side chain is built on the line from its
bead to CA: CB of VAL can then lie exactly on the mean position of its three neighbours, and CA, CB and OG of SER exactly
in line. The hydrogens came out as nan, and CG2AT stopped with "data must be finite, check for nan or inf values". The
coordinates are those of two such residues as pdb2gmx wrote them. No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_undefined_h_')
NAN = float('nan')

VALINE = [('N', 52.464, 42.026, 36.309), ('HN', 53.296, 42.400, 36.719), ('CA', 51.049, 42.947, 36.502),
          ('HA', 50.647, 42.089, 36.822), ('CB', 50.374, 44.147, 37.477), ('HB', NAN, NAN, NAN),
          ('CG1', 49.982, 44.034, 38.814), ('HG11', 49.616, 44.910, 39.129), ('HG12', 49.278, 43.329, 38.896),
          ('HG13', 50.772, 43.783, 39.373), ('CG2', 50.091, 45.460, 37.115), ('HG21', 49.695, 45.943, 37.896),
          ('HG22', 50.934, 45.917, 36.833), ('HG23', 49.440, 45.464, 36.356), ('C', 50.763, 43.636, 35.359),
          ('O', 50.294, 44.118, 36.215)]
SERINE = [('N', 30.263, 29.733, 43.122), ('HN', 30.476, 29.921, 42.163), ('CA', 29.263, 30.533, 43.722),
          ('HA', 29.522, 31.499, 43.698), ('CB', 28.788, 31.008, 43.247), ('HB1', NAN, NAN, NAN),
          ('HB2', NAN, NAN, NAN), ('OG', 28.044, 31.752, 42.503), ('HG1', NAN, NAN, NAN),
          ('C', 28.463, 29.833, 44.822), ('O', 28.063, 28.733, 44.722)]


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class TestUndefinedHydrogens(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # g_var reads the command line when it is first imported
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'cg.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import at_mod, g_var
        cls.at_mod, cls.g_var = at_mod, g_var

    @classmethod
    def tearDownClass(cls):
        # drop the package so another test module importing it reads its own command line
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)

    def checked(self, resname, atoms):
        """{atom: coordinates} of this pdb2gmx output after check_overlap_chain"""
        g_var = self.g_var
        g_var.working_dir = tempfile.mkdtemp(dir=TMP) + os.sep
        g_var.box_vec = 'CRYST1  100.000  100.000  100.000  90.00  90.00  90.00 P 1           1\n'
        os.mkdir(g_var.working_dir + 'OTHER')
        os.chdir(g_var.working_dir + 'OTHER')
        with open('OTHER_de_novo_0_gmx.pdb', 'w') as f:
            for n, (name, x, y, z) in enumerate(atoms, 1):
                f.write('ATOM  {:5d} {:<4} {:<4} {:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n'.format(
                    n, name if len(name) == 4 else ' ' + name, resname, 1, x, y, z))
        self.at_mod.check_overlap_chain(0, 'de_novo_', 'OTHER')
        with open('OTHER_de_novo_0_gmx_checked.pdb') as f:
            return {line[12:16].strip(): np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
                    for line in f if line.startswith('ATOM')}

    def test_undefined_hydrogens_go_beside_their_heavy_atom(self):
        for resname, atoms, parents in (('VAL', VALINE, {'HB': 'CB'}),
                                        ('SER', SERINE, {'HB1': 'CB', 'HB2': 'CB', 'HG1': 'OG'})):
            xyz = self.checked(resname, atoms)
            for hydrogen, parent in parents.items():
                with self.subTest(residue=resname, hydrogen=hydrogen):
                    self.assertAlmostEqual(np.linalg.norm(xyz[hydrogen] - xyz[parent]), 1.1, places=2)
                    others = [np.linalg.norm(xyz[hydrogen] - xyz[name]) for name in xyz if name not in (hydrogen, parent)]
                    self.assertGreater(min(others), 1.2)

    def test_other_atoms_stay(self):
        xyz = self.checked('VAL', VALINE)
        for name, *place in VALINE:
            if name != 'HB':
                self.assertEqual(list(xyz[name]), place)


if __name__ == '__main__':
    unittest.main()
