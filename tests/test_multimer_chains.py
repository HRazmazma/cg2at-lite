"""Proteins of several chains: fitting the supplied chains, chains across the box edge, and the final PDB.

High-resolution Martini 3 dimers to tetramers convert, but with a supplied structure or a frame from a simulation:
  - -group 0,2 1,3 always stopped with "Failed to parse chain sorting"
  - a group whose number is not one of its chains was turned about another group's centre
  - a structure for the second chain only stopped with KeyError
  - -group all put identical chains listed in another order 23 A from their place
  - a chain of another length, or a gap in it, sent the supplied chains to the wrong CG chains
  - chains in different periodic images stayed apart, and the final PDB had no chain IDs
  - the -refine report had one RMSD for the whole complex and angles across the ends of two chains
No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import contextlib
import copy
import io
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_multimer_')
MASS = {'N': 14.0, 'CA': 12.0, 'C': 12.0, 'O': 16.0}
BOX = 100.0
LENGTH = 12
SEQUENCE = 'ACDEFGHIKLMN'


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def turn(axis, degrees):
    """rotation matrix for row vectors"""
    x, y, z = np.array(axis) / np.linalg.norm(axis)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (np.eye(3) + s * k + (1 - c) * k.dot(k)).T


def monomer():
    """backbone of LENGTH residues of an irregular helix, about 16 A long, centred on the origin"""
    ca = [np.array([(2.3 + 0.05 * i) * np.cos(np.radians(100 * i)), 2.3 * np.sin(np.radians(100 * i)), 1.5 * i])
          for i in range(-1, LENGTH + 1)]
    ca = [xyz - np.mean(ca[1:-1], axis=0) for xyz in ca]
    return [{'N': here + 0.3 * (before - here), 'CA': here, 'C': here + 0.3 * (after - here),
             'O': here + 0.3 * (after - here) + [0, 0, 1.2]} for before, here, after in zip(ca, ca[1:], ca[2:])]


def tetramer():
    """four copies around a tilted four-fold axis, 7 A from it, in the middle of the box"""
    chains = []
    for i in range(4):
        spin = turn([0.2, 0.1, 1], 90 * i)
        chains.append([{name: (xyz.dot(turn([1, 0, 0], 25)) + [7, 0, 0]).dot(spin) + BOX / 2 for name, xyz in r.items()}
                       for r in monomer()])
    return chains


class Multimer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # g_var reads the command line when it is first imported
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'cg.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import at_mod, at_mod_p, g_var
        from cg2at_lite.bin.exceptions import InputError
        cls.at_mod, cls.at_mod_p, cls.g_var, cls.InputError = at_mod, at_mod_p, g_var, InputError

    @classmethod
    def tearDownClass(cls):
        # drop the package so another test module importing it reads its own command line
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)

    def cg(self, chains, resname='ALA'):
        """the CG protein and its built atoms as CG2AT holds them, numbered on through the chains"""
        g_var, number = self.g_var, 0
        g_var.res_top = {resname: {'ATOMS': list(MASS), 'atom_masses': MASS, 'CONNECT': {
            'N': {'atom': ['N'], 'Con_Bd': ['C'], 'dir': [-1]}, 'C': {'atom': ['C'], 'Con_Bd': ['N'], 'dir': [1]},
            'atoms': {'N': -1, 'C': 1}}}}
        g_var.p_residues, g_var.mod_residues, g_var.cg_input_resid = [resname], [], {}
        g_var.r_b_vec = np.eye(3) * BOX
        g_var.cg_residues, g_var.backbone_coords, built = {'PROTEIN': {}}, {}, {}
        g_var.system = {'PROTEIN': len(chains)}
        g_var.seq_cg = {'PROTEIN': {c: list(SEQUENCE[:len(residues)]) for c, residues in enumerate(chains)}}
        for c, residues in enumerate(chains):
            g_var.backbone_coords[c], built[c] = [], {}
            for atoms in residues:
                g_var.cg_residues['PROTEIN'][number] = {
                    n: {'coord': np.array(xyz), 'residue_name': resname} for n, xyz in atoms.items()}
                built[c][number] = {i: {'atom': n, 'res_type': resname, 'resid': number, 'coord': np.array(xyz),
                                        'frag_mass': MASS.get(n, 0)} for i, (n, xyz) in enumerate(atoms.items(), 1)}
                g_var.backbone_coords[c].append(np.append(atoms['CA'], 1))
                number += 1
        return built

    def supply(self, chains, ids=None):
        """chains: number of the supplied chain: its residues, or {position in the CG chain: residue} for a part"""
        chains = {c: residues if isinstance(residues, dict) else dict(enumerate(residues)) for c, residues in chains.items()}
        self.g_var.atomistic_protein_input_raw = {
            c: {r: {i: {'atom': n, 'res_type': 'ALA', 'resid': r, 'coord': np.array(xyz), 'frag_mass': MASS[n],
                        'chain': ids[c] if ids else ' '}
                    for i, (n, xyz) in enumerate(atoms.items(), 1)} for r, atoms in residues.items()}
            for c, residues in chains.items()}
        self.g_var.seq_at = {'PROTEIN': {c: [SEQUENCE[r] for r in residues] for c, residues in chains.items()}}
        self.g_var.atomistic_protein_input_aligned, self.g_var.cg_chain_group = {}, {}


class TestFitting(Multimer):

    def place(self, cg_chains, supplied, group, ids=None, first=None):
        """largest distance of a CA of the fitted structure from the CG one, per CG chain with a supplied structure.
        first: where in SEQUENCE each CG chain starts, if not all at 0"""
        g_var, at_mod_p = self.g_var, self.at_mod_p
        built = {c: dict(enumerate(residues.values())) for c, residues in self.cg(cg_chains).items()}
        for c, start in enumerate(first or []):
            g_var.seq_cg['PROTEIN'][c] = list(SEQUENCE[start:start+len(cg_chains[c])])
        #### the CG backbone is the centre of mass of the backbone, so that a perfect fit is one of 0 A
        for c, residues in enumerate(cg_chains):
            g_var.backbone_coords[c] = [np.append(np.average(list(r.values()), axis=0, weights=list(MASS.values())), 1)
                                        for r in residues]
        self.supply(supplied, ids)
        g_var.group_chains = copy.copy(group)
        at_mod_p.align_chain_sequence('PROTEIN')
        centred, com = at_mod_p.center_atomistic()
        fitted = at_mod_p.apply_rotations_to_chains(built, centred, *at_mod_p.rotate_protein_monomers(centred, built, com), com)
        return {c: max(np.linalg.norm(atom['coord'] - cg_chains[c][r]['CA']) for r, residue in fitted[c].items()
                       for atom in residue.values() if atom['atom'] == 'CA') for c in g_var.atomistic_protein_input_aligned}

    def moved(self, chains, degrees=130):
        return [[{n: xyz.dot(turn([1, 2, 0.5], degrees)) + [30, -20, 15] for n, xyz in r.items()} for r in c] for c in chains]

    def test_every_grouping_puts_the_chains_in_place(self):
        target = tetramer()
        supplied = dict(enumerate(self.moved(target)))
        for group in (None, 'chain', 'all', {0: 0, 2: 0, 1: 1, 3: 1}, {0: 0, 1: 0, 2: 1, 3: 1}, {1: 0, 2: 0}):
            with self.subTest(group=group):
                off = self.place(target, supplied, group)
                self.assertEqual(sorted(off), [0, 1, 2, 3])
                self.assertLess(max(off.values()), 0.01)

    def test_identical_chains_in_another_order(self):
        target = tetramer()
        for order in ([0, 2, 1, 3], [3, 1, 0, 2]):
            supplied = {c: self.moved(target)[o] for c, o in enumerate(order)}
            for group in ('all', {0: 0, 1: 0, 2: 1, 3: 1}):
                with self.subTest(order=order, group=group):
                    self.assertLess(max(self.place(target, supplied, group).values()), 0.01)

    def bent(self, degrees, scale=1):
        """a tetramer whose identical chains are bent in the middle by these angles, each by its own"""
        chains = []
        for chain, angle in zip([[{n: scale*(xyz-BOX/2) + BOX/2 for n, xyz in r.items()} for r in c] for c in tetramer()], degrees):
            hinge = chain[LENGTH//2]['CA']
            chains.append([{n: (xyz-hinge).dot(turn([1, 0.3, 0], angle if i > LENGTH//2 else 0)) + hinge for n, xyz in r.items()}
                           for i, r in enumerate(chain)])
        return chains

    def test_identical_chains_of_another_shape_in_another_order(self):
        # copies of a chain that are bent differently: without -group each was fitted as listed, on the wrong one
        angles = [0, 70, 140, 210, 280]
        target = self.bent(angles[:4], 3) + [[{n: xyz + [0, 0, 60] for n, xyz in r.items()} for r in self.bent([angles[4]], 3)[0]]]
        moved = self.moved(target)
        whole = lambda order: ({c: moved[o] for c, o in enumerate(order)}, None, dict(enumerate(order)))
        gaps = {c: {r: moved[o][r] for r in range(a, b)} for c, (o, a, b) in
                enumerate([(1, 0, 5), (1, 6, 12), (0, 0, 12), (3, 0, 7), (3, 8, 12), (4, 0, 12), (2, 0, 12)])}
        cases = {'two exchanged': whole([1, 0, 2, 3, 4]), 'three': whole([0, 2, 3, 1, 4]), 'all five': whole([1, 2, 3, 4, 0]),
                 'two pairs': whole([1, 0, 2, 4, 3]), 'one chain not supplied': whole([1, 2, 3, 0]),
                 'chains with a gap': (gaps, 'AABCCDE', {0: 1, 1: 1, 2: 0, 3: 3, 4: 3, 5: 4, 6: 2})}
        for name, (supplied, ids, expected) in cases.items():
            with self.subTest(name), contextlib.redirect_stdout(io.StringIO()) as out:
                off = self.place(target, supplied, None, ids)
                self.assertEqual(self.g_var.cg_chain_group, expected)
                self.assertLess(max(off.values()), 0.01)
                self.assertIn('have different shapes', out.getvalue())
        # a copy that is left over fits better than the one listed first
        with contextlib.redirect_stdout(io.StringIO()):
            off = self.place(target[:2], {0: moved[0], 1: moved[3], 2: moved[1]}, None)
        self.assertEqual(self.g_var.cg_chain_group, {0: 0, 2: 1})
        self.assertLess(max(off.values()), 0.01)

    def test_the_order_is_kept_if_the_shape_does_not_tell(self):
        moved = self.moved(self.bent([0, 0, 0, 0], 3))
        for name, degrees in (('as supplied', [0, 0, 0, 0]), ('all fit badly', [170, 160, 175, 150])):
            with self.subTest(name), contextlib.redirect_stdout(io.StringIO()) as out:
                self.place(self.bent(degrees, 3), dict(enumerate(moved)), None)
                self.assertEqual(self.g_var.cg_chain_group, {0: 0, 1: 1, 2: 2, 3: 3})
                self.assertNotIn('another order', out.getvalue())
        # with -group the position decides, not the shape
        target = self.bent([0, 70, 0, 0], 3)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            off = self.place(target, {c: self.moved(target)[o] for c, o in enumerate([1, 0, 3, 2])}, {0: 0, 1: 0})
        self.assertLess(max(off.values()), 0.01)
        self.assertNotIn('different shapes', out.getvalue())

    def test_copies_of_another_length_in_another_order(self):
        # only chains of the same length were compared: 23 A off
        whole = tetramer()
        target = [chain[:length] for chain, length in zip(whole, (12, 10, 12, 11))]
        supplied = {c: self.moved(whole)[o][:10] for c, o in enumerate([1, 0, 3, 2])}
        self.assertLess(max(self.place(target, supplied, 'all').values()), 0.01)

    def test_more_copies_than_the_cg_has(self):
        # two dimers of a crystal, listed A, A', B, B': the chains of one dimer are used
        dimer = tetramer()[:2]
        far = [[{n: xyz + [0, 0, 80] for n, xyz in r.items()} for r in chain] for chain in dimer]
        off = self.place(dimer, dict(enumerate(self.moved([dimer[0], far[0], dimer[1], far[1]]))), 'all')
        self.assertLess(max(off.values()), 0.01)
        self.assertIn(self.g_var.cg_chain_group, ({0: 0, 2: 1}, {1: 0, 3: 1}))
        # chains that do not fit as a whole
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.place(dimer, dict(enumerate(self.moved([dimer[0], far[1]]))), 'all')
        self.assertIn('does not fit the CG system as grouped', out.getvalue())

    def test_the_copy_that_fits_is_used(self):
        # a CG of one or two chains, and a crystal structure with more copies, which lack other residues
        whole = [[{n: xyz + [0, 0, 40 * c] for n, xyz in r.items()} for r in chain] for c, chain in enumerate(tetramer())]
        moved = self.moved(whole)
        part = lambda c, a, b: {r: moved[c][r] for r in range(a, b)}
        cases = {'an incomplete copy first': ([whole[1]], None, [(0, 0, 4), (0, 5, 8), (1, 0, 12)], {2: 0}),
                 'CG divided at the gaps of the second copy': ([whole[1][:6], whole[1][7:]], [0, 7],
                                                                [(0, 0, 3), (0, 4, 10), (1, 0, 6), (1, 7, 12)], {2: 0, 3: 1}),
                 'a piece of another copy that fits in a gap': ([whole[0]], None, [(0, 0, 4), (0, 8, 12), (1, 0, 3), (1, 4, 8)], {0: 0, 1: 0}),
                 'the pair that fits is shorter': ([whole[0], whole[2]], None, [(0, 0, 12), (1, 0, 12), (2, 0, 11), (3, 0, 11)], {0: 0, 2: 1})}
        for name, (target, first, parts, expected) in cases.items():
            for group in (None, 'all'):
                if group is None and 'pair' in name:
                    continue
                with self.subTest(case=name, group=group):
                    off = self.place(target, {i: part(*p) for i, p in enumerate(parts)}, group, [str(p[0]) for p in parts], first)
                    self.assertEqual(self.g_var.cg_chain_group, expected)
                    self.assertLess(max(off.values()), 0.3)

    def test_different_chains_that_do_not_fit_as_grouped(self):
        # each chain has only one place, and they are supplied in another arrangement
        target = [tetramer()[0], tetramer()[1][:8]]
        apart = [target[0], [{n: xyz + [0, 0, 60] for n, xyz in r.items()} for r in target[1]]]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.place(target, dict(enumerate(self.moved(apart))), 'all')
        self.assertIn('does not fit the CG system as grouped', out.getvalue())

    def test_many_more_copies_than_the_cg_has(self):
        # took minutes: every part of an extra copy tried to move all others
        chain = monomer()
        copies = [[{n: xyz + [30*c, 0, 0] for n, xyz in r.items()} for r in chain] for c in range(24)]
        ends = ((0, 3), (4, 5), (6, 9), (10, 12))
        supplied = {i: {r: copies[c][r] for r in range(a, b)} for i, (c, (a, b)) in enumerate((c, e) for c in range(24) for e in ends)}
        ids = [str(c) for c in range(24) for _ in ends]
        start = time.time()
        for group in (None, 'all'):
            off = self.place(copies[12:], supplied, group, ids)
            self.assertLess(max(off.values()), 0.01)
        self.assertLess(time.time() - start, 30)

    def test_groups_name_the_cg_chains(self):
        # two dimers of CG chains 0+1 and 2+3, each turned on its own, listed as 0, 2, 1, 3
        target = tetramer()
        one, two = self.moved(target, 130), self.moved(target, 40)
        supplied = {0: one[0], 1: two[2], 2: one[1], 3: two[3]}
        self.assertLess(max(self.place(target, supplied, {0: 0, 1: 0, 2: 1, 3: 1}).values()), 0.01)
        self.assertEqual(self.g_var.group_chains, {0: 0, 1: 0, 2: 1, 3: 1})
        self.assertGreater(max(self.place(target, supplied, 'all').values()), 1)

    def test_identical_chains_with_other_residues_missing(self):
        target = tetramer()
        whole = self.moved(target)
        for order in ([0, 1, 2, 3], [0, 2, 1, 3], [2, 1, 3]):
            ends = [(0, 12), (1, 12), (0, 11), (2, 12)]
            supplied = {c: {r: whole[o][r] for r in range(*ends[c])} for c, o in enumerate(order)}
            with self.subTest(order=order):
                off = self.place(target, supplied, 'all')
                self.assertEqual(len(off), len(order))
                self.assertLess(max(off.values()), 0.2)     # the missing ends move the centre a little

    def test_parts_of_a_chain_stay_together(self):
        # chain A lacks its second half, and chain B has a gap: the second part of B fits the hole in A
        target = tetramer()
        whole = self.moved(target)
        supplied = {0: whole[0][:5], 1: whole[1][:5], 2: {r: whole[1][r] for r in range(7, 12)}, 3: whole[2], 4: whole[3]}
        for group in (None, 'all', {0: 0, 1: 0, 2: 1, 3: 1}, {1: 0, 2: 0}):
            with self.subTest(group=group):
                off = self.place(target, supplied, group, 'ABBCD')
                self.assertEqual(self.g_var.cg_chain_group, {0: 0, 1: 1, 2: 1, 3: 2, 4: 3})
                self.assertLess(max(off.values()), 1e-6 if group is None else 0.2)

    def test_parts_go_to_the_copy_they_come_from(self):
        # every part fits in every copy of the chain by its sequence; {part: (copy, first and last residue)}
        halves = [(c, *ends) for c in range(4) for ends in ((0, 5), (7, 12))]
        layouts = {'cut chains, a letter each': (halves, 'AaBbCcDd'),
                   'first halves, then second halves': (halves[::2] + halves[1::2], 'ABCDabcd'),
                   'another order': ([halves[i] for i in (5, 0, 6, 3, 2, 7, 4, 1)], 'abcdefgh'),
                   'chains with a gap, no letters': (halves, ' ' * 8),
                   'one letter for all': ([(c, 0, 12) for c in (2, 0, 3, 1)], 'AAAA'),
                   'a gap in one chain, one letter': (halves[:2] + [(c, 0, 12) for c in (1, 2, 3)], 'AAAAA'),
                   'one chain without its first half': ([(0, 7, 12), (1, 0, 12), (2, 0, 5), (2, 7, 12), (3, 0, 12)], 'ABCCD'),
                   'one chain not supplied': (halves[2:], 'BBCCDD')}
        whole, apart = tetramer(), [chain[a:b] for chain in tetramer() for a, b in ((0, 5), (7, 12))]
        for target in (whole, apart):
            moved = self.moved(whole)
            for name, (parts, letters) in layouts.items():
                if target is apart and any(b - a > 5 for _, a, b in parts):
                    continue
                supplied = {i: {r: moved[c][r] for r in range(a, b)} for i, (c, a, b) in enumerate(parts)}
                for group in (None, 'all'):
                    with self.subTest(layout=name, group=group, cg_chains=len(target)):
                        off = self.place(target, supplied, group, letters, None if target is whole else [0, 7]*4)
                        self.assertEqual(len(self.g_var.cg_chain_group), len(parts))
                        self.assertLess(max(off.values()), 0.01)

    def test_residue_numbers_that_run_on_through_all_chains(self):
        # a .gro file without chain letters, renumbered from the first residue to the last
        target = tetramer()
        moved = self.moved(target)
        supplied = {i: {r: moved[c][r] for r in range(a, b)} for i, (c, a, b) in
                    enumerate([(0, 0, 5), (0, 7, 12), (1, 0, 12), (2, 0, 5), (2, 7, 12), (3, 0, 12)])}
        with mock.patch.object(self.at_mod_p, 'divide_input_as_cg') as divide:
            def renumber(_):
                for i, residue in enumerate(r for part in self.g_var.atomistic_protein_input_raw.values() for r in part.values()):
                    for atom in residue.values():
                        atom['number'] = i
            divide.side_effect = renumber
            off = self.place(target, supplied, None)
        self.assertEqual(self.g_var.cg_chain_group, {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3})
        self.assertLess(max(off.values()), 0.01)

    def test_a_part_moves_for_a_chain_that_fits_nowhere_else(self):
        # both halves of a cut chain are put on the first CG chain, the only one that the whole chain after them fits in
        whole = tetramer()[:2]
        target = [whole[0], whole[1][:5], whole[1][7:]]
        moved = self.moved(whole)
        off = self.place(target, {0: moved[1][:5], 1: {r: moved[1][r] for r in range(7, 12)}, 2: moved[0]}, None, 'BBA', [0, 0, 7])
        self.assertEqual(self.g_var.cg_chain_group, {0: 1, 1: 2, 2: 0})
        self.assertLess(max(off.values()), 0.01)

    def test_a_shorter_chain_leaves_the_longer_ones_free(self):
        # two chains of 12 residues and one of 11, in another order: 0 fits in all, but belongs on 1
        target = tetramer()[:3]
        target[1] = target[1][:-1]
        whole = self.moved(target)
        off = self.place(target, {0: whole[1], 1: whole[0], 2: whole[2]}, None)
        self.assertEqual(self.g_var.cg_chain_group, {0: 1, 1: 0, 2: 2})
        self.assertLess(max(off.values()), 0.01)
        # half a chain fits in all three as well, but the two whole chains after it need 0 and 1
        target = tetramer()[:3]
        target[2] = target[2][:-1]
        whole = self.moved(target)
        self.place(target, {0: whole[2][:7], 1: whole[0], 2: whole[1]}, None)
        self.assertEqual(self.g_var.cg_chain_group, {0: 2, 1: 0, 2: 1})

    def test_sequence_overview_with_gaps(self):
        from cg2at_lite.bin import gen
        whole = self.moved(tetramer())
        supplied = {0: whole[0][:5], 1: {r: whole[0][r] for r in range(7, 12)}, 2: whole[1], 3: whole[2], 4: whole[3], 5: whole[3][:4]}
        self.place(tetramer(), supplied, None)
        self.g_var.user_at_input = True
        text = gen.print_sequence_info('PROTEIN')
        self.assertIn('-------IKLMN', text)
        self.assertIn('AT chain: 2 -> Group 1 -> CG chain 1', text)
        self.assertIn('AT chain: 5 -> not in the CG protein', text)

    def test_structure_for_the_second_chain_only(self):
        target = tetramer()[:2]
        target[0] = target[0][:-2]
        for group in (None, 'all'):
            with self.subTest(group=group):
                off = self.place(target, {0: self.moved(target)[1]}, group)
                self.assertEqual(list(off), [1])
                self.assertLess(off[1], 0.01)

    def test_unknown_chain_in_group(self):
        target = tetramer()
        with self.assertRaises(self.InputError):
            self.place(target, dict(enumerate(target)), {0: 0, 4: 0})
        # four CG chains, but only two supplied: a group can name a CG chain that has no supplied structure
        self.assertLess(max(self.place(target, dict(enumerate(target[:2])), {0: 0, 1: 0, 2: 0}).values()), 0.01)


class TestPeriodicImages(Multimer):

    def setUp(self):
        self.g_var.args.box = None

    def spread(self, built):
        """distance of each chain's centre from that of the whole protein"""
        centres = [np.mean([a['coord'] for r in built[c].values() for a in r.values()], axis=0) for c in built]
        return np.linalg.norm(np.array(centres) - np.mean(centres, axis=0), axis=1)

    def test_chains_across_the_box_edge_are_put_together(self):
        whole = tetramer()
        apart = [[{n: xyz + BOX * np.array(image) for n, xyz in r.items()} for r in c]
                 for c, image in zip(whole, ([0, 0, 0], [1, 0, 0], [0, -1, 1], [0, 0, 0]))]
        built = self.cg(apart)
        self.assertGreater(self.spread(built).max(), 40)
        self.assertEqual(sorted(self.at_mod_p.gather_protein_chains(built)), [1, 2])
        self.assertLess(self.spread(built).max(), 10)
        for c in built:                 # beads, built atoms and backbone move together
            for i, residue in enumerate(built[c]):
                ca = [a['coord'] for a in built[c][residue].values() if a['atom'] == 'CA'][0]
                np.testing.assert_allclose(ca, whole[c][i]['CA'] - whole[0][0]['CA'] + apart[0][0]['CA'], atol=1e-6)
                np.testing.assert_allclose(self.g_var.cg_residues['PROTEIN'][residue]['CA']['coord'], ca)
                np.testing.assert_allclose(self.g_var.backbone_coords[c][i], np.append(ca, 1))

    def test_a_complex_that_is_whole_stays(self):
        built = self.cg(tetramer())
        before = copy.deepcopy(built)
        self.assertEqual(self.at_mod_p.gather_protein_chains(built), [])
        np.testing.assert_array_equal(built[3][3 * LENGTH][1]['coord'], before[3][3 * LENGTH][1]['coord'])

    def test_separate_proteins_stay(self):
        far = [[{n: xyz + shift for n, xyz in r.items()} for r in monomer()] for shift in (20, 50, 75)]
        built = self.cg(far)
        before = copy.deepcopy(built)
        self.assertEqual(self.at_mod_p.gather_protein_chains(built), [])
        for c in built:
            np.testing.assert_array_equal(built[c][c * LENGTH][1]['coord'], before[c][c * LENGTH][1]['coord'])

    def test_chains_several_boxes_away_come_back_to_the_box(self):
        # a trajectory made with -pbc nojump, in a skewed box
        whole = tetramer()
        vectors = np.array([[BOX, 0, 0], [30, 95, 0], [-20, 40, 80]]).T
        apart = [[{n: xyz + vectors.dot(image) for n, xyz in r.items()} for r in c]
                 for c, image in zip(whole, ([7, -3, 0], [7, -3, 0], [2, 5, -4], [7, -3, 0]))]
        built = self.cg(apart)
        self.g_var.r_b_vec = vectors
        self.assertEqual(self.at_mod_p.gather_protein_chains(built), [2])
        self.assertLess(self.spread(built).max(), 10)
        centre = np.mean([a['coord'] for c in built.values() for r in c.values() for a in r.values()], axis=0)
        inside = np.linalg.solve(vectors, centre)
        self.assertTrue(np.all((inside >= 0) & (inside < 1)), inside)

    def test_chains_that_touch_as_they_are_stay_so(self):
        # an endless fibre: every chain touches the next one, and the last touches the first through the box edge
        step = BOX / 5
        fibre = [[{n: xyz + [50, 50, 10 + step * c] for n, xyz in r.items()} for r in monomer()] for c in range(5)]
        built = self.cg(fibre)
        before = copy.deepcopy(built)
        self.assertEqual(self.at_mod_p.gather_protein_chains(built), [])
        np.testing.assert_array_equal(built[4][4 * LENGTH][1]['coord'], before[4][4 * LENGTH][1]['coord'])

    def test_segment_rmsd_ignores_the_periodic_image(self):
        g_var, whole = self.g_var, tetramer()[:1]
        built = self.cg(whole)
        g_var.working_dir = tempfile.mkdtemp(dir=TMP) + os.sep
        g_var.start_dir, g_var.input_directory = TMP + os.sep, os.path.join(TMP, 'INPUT') + os.sep
        os.makedirs(os.path.join(g_var.working_dir, 'PROTEIN', 'MIN'))
        with open(os.path.join(g_var.working_dir, 'PROTEIN', 'MIN', 'PROTEIN_aligned_0.pdb'), 'w') as f:
            for n, atom in enumerate((a for r in built[0].values() for a in r.values()), 1):
                xyz = atom['coord'] + [0, BOX, 0]
                f.write('ATOM  {:5d}  {:<3} ALA  {:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n'.format(
                    n, atom['atom'], atom['resid'], *xyz))
        g_var.atomistic_protein_input_aligned = {0: {'0:' + str(LENGTH): {}}}
        self.assertLess(float(self.at_mod_p.RMSD_measure_aligned(built)[0][0]), 0.01)      # rounding of the PDB


class TestChainEnds(Multimer):

    def breaks(self, gap):
        """does a chain end between two residues numbered on whose C and N beads are this far apart?"""
        first = {'N': np.zeros(3), 'CA': np.array([1.5, 0, 0]), 'C': np.array([2.5, 0, 0]), 'O': np.array([2.5, 1, 0])}
        second = {n: xyz + [2.5 + gap, 0, 0] for n, xyz in first.items()}
        self.cg([[first, second]])
        self.g_var.cg_input_resid = {0: 228, 1: 229}
        return self.at_mod.BB_connectivity([], [], self.g_var.cg_residues['PROTEIN'], {1: {'atom': 'C', 'coord': np.zeros(3)}},
                                           0, 'C', 'ALA')[2]

    def test_chains_merged_into_one_molecule_are_told_apart_by_distance(self):
        self.assertTrue(self.breaks(5.0))       # the end of one chain near the start of the next
        self.assertFalse(self.breaks(1.65))     # the longest bond seen in simulations

    def test_disulphide_bond_between_chains_is_reported(self):
        chains = tetramer()[:2]
        for c, residue in ((0, 6), (1, 2)):
            chains[c][residue]['SC1'] = np.array([50.0, 50.0, 50.0 + 2.4 * c])
        self.g_var.coord_atomistic = self.cg(chains, 'CYS')
        self.assertEqual(self.at_mod_p.find_disulphide_bonds_between_chains(), [((0, 6), (1, 2))])
        self.g_var.cg_residues['PROTEIN'][6]['SC1']['coord'] = np.array([50.0, 50.0, 46.0])
        self.assertEqual(self.at_mod_p.find_disulphide_bonds_between_chains(), [])


class FinalPDB(Multimer):

    def write(self, chains, solvent=2):
        lines, n = ['TITLE     Something clever....\n', 'MODEL        1\n'], 0
        def atom(name, resname, resid, xyz):
            return 'ATOM  {:5d} {:<4} {:<4} {:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00           {}\n'.format(
                n, ' ' + name, resname, resid, *xyz, name[0])
        for residues in chains:
            for r, atoms in enumerate(residues):
                for name, xyz in atoms.items():
                    n += 1
                    lines.append(atom(name, 'ALA', r, xyz))
        for w in range(solvent):
            n += 1
            lines.append(atom('OW', 'SOL', w, (w, 0, 0)))
        path = os.path.join(tempfile.mkdtemp(dir=TMP), 'final.pdb')
        with open(path, 'w') as f:
            f.writelines(lines + ['TER\n', 'ENDMDL\n'])
        return path

    def read(self, path):
        with open(path) as f:
            return f.readlines()


class TestFinalPDB(FinalPDB):

    def test_chain_letters_ends_and_periodic_images(self):
        whole = tetramer()
        self.cg(whole)
        apart = [[{n: xyz + [BOX * (c == 2), 0, -BOX * (c == 1)] for n, xyz in r.items()} for r in chain]
                 for c, chain in enumerate(whole)]
        path = self.write(apart)
        given = [line for line in self.read(path) if line.startswith('ATOM')]
        for repeat in range(2):         # a resumed run labels the same file again
            self.at_mod_p.label_protein_chains(path)
            lines = self.read(path)
            atoms = [line for line in lines if line.startswith('ATOM')]
            self.assertEqual(''.join(line[21] for line in atoms), ''.join(4 * LENGTH * c for c in 'ABCD') + '  ')
            self.assertEqual(sum(line.startswith('TER') for line in lines), 5)
            self.assertTrue(lines[2 + 4 * LENGTH].startswith('TER'))
            self.assertEqual([line[:21] + line[22:30] + line[54:] for line in atoms],
                             [line[:21] + line[22:30] + line[54:] for line in given])
            xyz = np.array([[float(line[i:i + 8]) for i in (30, 38, 46)] for line in atoms[:-2]])
            np.testing.assert_allclose(xyz, [p for c in whole for r in c for p in r.values()], atol=0.002)

    def test_one_chain_is_left_as_it_is(self):
        self.cg(tetramer()[:1])
        path = self.write(tetramer()[:1])
        before = self.read(path)
        self.at_mod_p.label_protein_chains(path)
        self.assertEqual(self.read(path), before)

    def test_file_that_does_not_fit_the_chains_is_left_as_it_is(self):
        self.cg(tetramer())
        path = self.write(tetramer()[:3])
        before = self.read(path)
        self.at_mod_p.label_protein_chains(path)
        self.assertEqual(self.read(path), before)


class TestRefineReport(FinalPDB):

    def setUp(self):
        try:
            from cg2at_lite.bin import cg2at_refine
        except ImportError as exc:
            self.skipTest(str(exc))
        self.refine = cg2at_refine

    def test_no_dihedrals_across_two_chains(self):
        whole = tetramer()
        self.cg(whole)
        path = self.write(whole, solvent=0)
        self.assertIsNone(self.refine.chain_lengths_from_pdb(path))
        for labelled in range(2):       # the PDB from before the NVT run has no chain letters or others
            lengths = [LENGTH] * 4
            labels = [entry[0] for entry in self.refine._get_phi_psi_all(path, lengths)]
            self.assertEqual(labels, ['{}:ALA{}'.format(c, r) for c in 'ABCD' for r in range(1, LENGTH - 1)])
            self.at_mod_p.label_protein_chains(path)
        self.assertEqual(self.refine.chain_lengths_from_pdb(path), lengths)
        # one chain is written without a letter, whatever the PDB says
        self.assertEqual(self.refine._get_phi_psi_all(path)[0][0], 'ALA1')

    def test_rmsd_of_every_chain(self):
        # the restrained model has chain 1 and 3 turned, which moves no atom within a chain; chain 2 is distorted
        whole = tetramer()
        self.cg(whole)
        model = [[{n: (xyz - 50).dot(turn([1, 0, 0], 20 * (c % 2))) + 50 + [0, 0, 2.0 * (c == 2 and i % 2)] for n, xyz in r.items()}
                  for i, r in enumerate(chain)] for c, chain in enumerate(whole)]
        first, second = self.write(whole, solvent=0), self.write(model, solvent=0)
        # the CG frame is wrapped into a small box bead by bead
        box = 70.0
        cg = self.write([[{n: np.mod(xyz + 20, box) for n, xyz in r.items()} for r in chain] for chain in whole], solvent=0)
        with open(cg) as f:
            lines = f.readlines()
        with open(cg, 'w') as f:
            f.writelines(['CRYST1{0:9.3f}{0:9.3f}{0:9.3f}  90.00  90.00  90.00 P 1           1\n'.format(box)] + lines)
        wrapped = self.refine.mda.Universe(cg).select_atoms('name CA').positions
        self.assertGreater(np.linalg.norm(np.diff(wrapped, axis=0), axis=1).max(), 50)
        lengths = [LENGTH] * 4
        same = self.refine.calculate_rmsd_vs_cg_per_chain(first, cg, lengths)
        other = self.refine.calculate_rmsd_vs_cg_per_chain(second, cg, lengths)
        self.assertLess(max(same), 1)               # centre of the backbone atoms against CA
        np.testing.assert_allclose(np.array(other)[[0, 1, 3]], np.array(same)[[0, 1, 3]], atol=0.005)
        self.assertGreater(other[2], same[2] + 0.5)
        self.assertGreater(self.refine.calculate_rmsd_ca(first, second), self.refine.calculate_rmsd_ca(first, second, lengths) + 0.5)
        # residues that do not add up: one fit for the whole protein, as before
        self.assertEqual(self.refine.calculate_rmsd_ca(first, second, [LENGTH] * 3), self.refine.calculate_rmsd_ca(first, second))


if __name__ == '__main__':
    unittest.main()
