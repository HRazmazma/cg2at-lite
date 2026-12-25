"""Disulphide bonds: which sulphurs of the supplied structure are compared, and bonded cysteines near a third one.

  - the sulphurs of two copies of a chain were compared with each other: two chains that touch at a cysteine made a bond
    inside each chain, and a bond of one copy was given to pieces of two copies
  - of three cysteines within 7 A none was bonded, also with two of them at the distance of a bond in the CG model
    (1DIX Cys25-Cys81), and the bond of a CXXC motif was never found
No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_disulphide_')
SEQUENCE = 'AGCLKSVVECKLG'


class TestDisulphides(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'x.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import at_mod_p, g_var
        cls.p, cls.g = at_mod_p, g_var

    @classmethod
    def tearDownClass(cls):
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)
        shutil.rmtree(TMP, ignore_errors=True)

    def supply(self, sulphurs, group):
        """one supplied chain per {position of a cysteine: coordinate}; group: its CG chain, None if it has none"""
        self.g.seq_cg = {'PROTEIN': {0: list(SEQUENCE), 1: list(SEQUENCE)}}
        self.g.seq_at = {'PROTEIN': {i: list(SEQUENCE) for i in range(len(sulphurs))}}
        self.g.atomistic_protein_input_raw = {
            i: {r: {1: {'atom': 'SG' if r in held else 'CA', 'coord': np.array(held.get(r, (99, 99, 99)), dtype=float),
                        'res_type': 'CYS' if r in held else 'ALA'}} for r in range(len(SEQUENCE))}
            for i, held in enumerate(sulphurs)}
        self.g.cg_chain_group = {i: chain for i, chain in enumerate(group) if chain is not None}
        self.g.user_at_input = True

    def test_sulphurs_of_two_copies_are_not_compared(self):
        # Cys2 of one copy touches Cys9 of the other; inside each copy they are 12 A apart
        copies = [{2: (0, 0, 0), 9: (12, 0, 0)}, {2: (14, 0, 0), 9: (2, 0, 0)}]
        for group in ((0, 1), (0, None), (None, None)):
            self.supply(copies, group)
            self.assertIs(self.p.disulphide_in_input(0, 2, 9), False, group)
        # bonded in any copy
        self.supply([copies[0], {2: (20, 0, 0), 9: (22, 0, 0)}], (0, 1))
        self.assertIs(self.p.disulphide_in_input(0, 2, 9), True)

    def test_pieces_of_a_copy_are_compared(self):
        # each piece holds one of the two cysteines
        pieces = [{2: (0, 0, 0)}, {9: (2, 0, 0)}]
        self.supply(pieces, (0, 0))
        self.assertIs(self.p.disulphide_in_input(0, 2, 9), True)
        self.supply(pieces, (0, 1))
        self.assertIsNone(self.p.disulphide_in_input(0, 2, 9))
        # two parts of one supplied chain, of which one is on no CG chain
        self.supply(pieces, (0, None))
        self.assertIsNone(self.p.disulphide_in_input(0, 2, 9))
        for part, numbers in ((0, range(1, 7)), (1, range(8, 21))):
            for residue, number in zip(self.g.atomistic_protein_input_raw[part].values(), numbers):
                residue[1].update({'chain': 'A', 'number': number})
        self.g.atomistic_protein_input_raw[0] = {r: x for r, x in self.g.atomistic_protein_input_raw[0].items() if r < 6}
        self.g.seq_at['PROTEIN'][0] = list(SEQUENCE)[:6]
        self.assertIs(self.p.disulphide_in_input(0, 2, 9), True)

    def search(self, cysteines, silent=True, answers=()):
        """bonds found between {residue: sulphur} of a CG chain without a supplied structure"""
        self.g.user_at_input, self.g.atomistic_protein_input_raw = False, {}
        self.g.coord_atomistic = {0: {r: {1: {'atom': 'SG' if r in cysteines else 'CA', 'res_type': 'CYS' if r in cysteines else 'ALA',
                                              'coord': np.array(cysteines.get(r, (0, 0, 0)), dtype=float)}} for r in range(100)}}
        self.g.skip_disul, self.g.user_cys_bond = {0: False}, {}
        asked = mock.Mock(side_effect=answers)
        with mock.patch.object(self.g.args, 'silent', silent), mock.patch('builtins.input', asked), \
                contextlib.redirect_stdout(io.StringIO()):
            self.p.find_disulphide_bonds_de_novo()
        return [[int(r) for r in bond] for bond in self.g.user_cys_bond[0]], asked.call_count

    def test_bonded_pair_near_a_third_cysteine(self):
        self.assertEqual(self.search({25: (0, 0, 0), 81: (2.4, 0, 0), 60: (6, 0, 0)})[0], [[25, 81]])
        # two bonds within 7 A of each other
        two = self.search({5: (0, 0, 0), 25: (0, 4, 0), 60: (2.4, 0, 0), 81: (2.4, 4, 0)})[0]
        self.assertEqual(sorted(two), [[5, 60], [25, 81]])

    def test_motif_of_two_cysteines(self):
        self.assertEqual(self.search({30: (0, 0, 0), 33: (2.4, 0, 0)})[0], [[30, 33]])
        # not bonded, as in a zinc finger
        self.assertEqual(self.search({30: (0, 0, 0), 33: (3.8, 0, 0)})[0], [])

    def test_distance_given_by_the_user(self):
        with mock.patch.object(self.g.args, 'cys', 2.2):
            self.assertEqual(self.search({25: (0, 0, 0), 81: (2.4, 0, 0)})[0], [])

    def test_wider_search_is_as_before(self):
        self.assertEqual(self.search({25: (0, 0, 0), 81: (6, 0, 0)})[0], [[25, 81]])
        self.assertEqual(self.search({25: (0, 0, 0), 81: (6.8, 0, 0), 60: (3.4, 0, 0)})[0], [])

    def test_every_pair_is_asked_about_once(self):
        self.assertEqual(self.search({25: (0, 0, 0), 81: (2.4, 0, 0)}, False, ['n']), ([], 1))
        self.assertEqual(self.search({25: (0, 0, 0), 81: (2.4, 0, 0)}, False, ['y']), ([[25, 81]], 1))


if __name__ == '__main__':
    unittest.main()
