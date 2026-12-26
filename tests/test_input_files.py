"""What is read from the user's files, and what a second run in the same folder does.

  - a supplied structure with alternate locations (A and B of the same atoms) held both; its names were 'AHIS' and 'BHIS'
    for the reader, so those residues or atoms were left out
  - the residue numbers of the supplied structure were lost: AT_INPUT_n.pdb is numbered on from 0
  - histidines named HID or HIP and cysteines named CYX (AMBER) were not known
  - an input file changed after the first run, or two of the same name, was ignored without a word
  - -refine added to a folder of an earlier run was reported as done, but not used, and FINAL kept the old model
  - a space in the path of the output folder stopped GROMACS with an unrelated message
  - a chain cut by the box edge of the supplied structure was joined with the box of the CG system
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_input_')
BACKBONE = (('N', -1.2, 0.5), ('CA', 0.0, 0.0), ('C', 1.2, 0.5), ('O', 1.2, 1.7))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def pdb(residues, renumber=False):
    """residues: [(number, name, {atom: letters of its alternate locations})], 3.8 A apart; renumber: as editconf -resnr 0"""
    lines, n = [], 0
    for i, (number, resname, alternate) in enumerate(residues):
        for atom, dx, y in BACKBONE:
            for k, letter in enumerate(alternate.get(atom, ' ')):
                n += 1
                lines.append('ATOM  {:5d}  {:<3}{}{:<4}A{:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n'.format(
                    n, atom, letter, resname, i if renumber else number, 3.8 * i + dx, y + 0.1 * k, 0.0))
    return ''.join(lines) + 'END\n'


class InputFiles(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'cg.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import cg2at, gen, gro, g_var, read_in
        from cg2at_lite.bin.exceptions import InputError
        cls.cg2at, cls.gen, cls.gro, cls.g, cls.read_in, cls.InputError = cg2at, gen, gro, g_var, read_in, InputError

    @classmethod
    def tearDownClass(cls):
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)

    def setUp(self):
        self.folder(tempfile.mkdtemp(dir=TMP))

    def folder(self, path):
        g = self.g
        g.start_dir = os.path.join(TMP, '')
        g.working_dir = os.path.join(path, '')
        g.final_dir, g.input_directory, g.merged_directory = (g.working_dir + name + '/' for name in ('FINAL', 'INPUT', 'MERGED'))
        for name in ('FINAL', 'INPUT', 'MERGED'):
            os.makedirs(g.working_dir + name, exist_ok=True)

    def write(self, name, text):
        os.makedirs(os.path.dirname(os.path.abspath(name)), exist_ok=True)
        with open(name, 'w') as handle:
            handle.write(text)
        return name

    def quietly(self, function, *arguments):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*arguments)


class TestSuppliedStructure(InputFiles):

    def read(self, residues):
        """{chain: {residue: {atom number: atom}}} of the file as collect_input leaves it"""
        g = self.g
        for name in ('ALA', 'HIS', 'CYS'):
            g.res_top[name] = {'CONNECT': {'atoms': {'N': -1, 'C': 1}}, 'ATOMS': [atom for atom, _, _ in BACKBONE],
                               'atom_masses': dict.fromkeys(('N', 'CA', 'C', 'O'), 12.0)}
            if name not in g.p_residues:
                g.p_residues.append(name)
        g.r_b_vec, g.chain_count = [[500.0, 0, 0], [0, 500.0, 0], [0, 0, 500.0]], 0
        self.write(g.input_directory + 'crystal.pdb', pdb(residues))
        path = self.write(g.input_directory + 'AT_INPUT_0.pdb', pdb(residues, renumber=True))
        with mock.patch.object(g.args, 'a', ['/somewhere/crystal.pdb']):
            return self.read_in.read_in_atomistic(path)[0]

    def test_first_alternate_location_is_read(self):
        both = {'N': 'AB', 'CA': 'AB', 'C': 'AB', 'O': 'AB'}
        chains = self.read([(1, 'ALA', {}), (2, 'HIS', both), (3, 'ALA', {'O': 'BC'}), (4, 'ALA', {'CA': 'AB'})])
        self.assertEqual(len(chains), 1)
        self.assertEqual([[atom['atom'] for atom in residue.values()] for residue in chains[0].values()], [['N', 'CA', 'C', 'O']] * 4)
        self.assertEqual({atom['res_type'] for atom in chains[0][1].values()}, {'HIS'})
        self.assertEqual([round(float(atom['coord'][1]), 1) for atom in chains[0][1].values()], [0.5, 0.0, 0.5, 1.7])

    def test_one_residue_of_two_kinds(self):
        # Ser and Ala at the same number: editconf makes two residues of them
        kinds = [(1, 'ALA', {}), (2, 'CYS', {a: 'A' for a in ('N', 'CA', 'C', 'O')}), (2, 'ALA', {a: 'B' for a in ('N', 'CA', 'C', 'O')}),
                 (3, 'ALA', {})]
        chains = self.read(kinds)
        self.assertEqual([next(iter(r.values()))['res_type'] for c in chains.values() for r in c.values()], ['ALA', 'CYS', 'ALA'])

    def test_file_without_protein(self):
        with self.assertRaisesRegex(self.InputError, 'no protein residues'):
            self.read([(1, 'LIG', {})])

    def read_cut(self, cell, moved, original=None):
        """x and y of the CA atoms of ten residues, the last five moved by (x, y), as from a frame of a simulation with
        this CRYST1 line; original: that line in the user's .pdb file, which is a .gro file without it"""
        g, lines = self.g, []
        residues = [(number, 'ALA', {}) for number in range(1, 11)]
        self.read(residues)     #### sets the residue up, and the box of the CG system: 500 A
        for line in pdb(residues, renumber=True).splitlines(keepends=True):
            if line.startswith('ATOM') and int(line[22:26]) > 4:
                line = '{}{:8.3f}{:8.3f}{}'.format(line[:30], float(line[30:38])+moved[0], float(line[38:46])+moved[1], line[46:])
            lines.append(line)
        name = 'frame.gro' if original is None else 'frame.pdb'
        self.write(g.input_directory + name, 'not read\n0\n' if original is None else original + ''.join(lines))
        path = self.write(g.input_directory + 'AT_INPUT_0.pdb', cell + ''.join(lines))
        g.chain_count = 0
        with mock.patch.object(g.args, 'a', ['/somewhere/' + name]):
            chains = self.read_in.read_in_atomistic(path)[0]
        return [[round(float(x), 1) for x in atom['coord'][:2]] for chain in chains.values() for residue in chain.values()
                for atom in residue.values() if atom['atom'] == 'CA']

    def test_chain_cut_by_the_box_of_the_supplied_structure(self):
        whole, cut = [[round(3.8 * i, 1), 0.0] for i in range(10)], '{:<6}{:9.3f}{:9.3f}{:9.3f}{:7.2f}{:7.2f}{:7.2f} P 1           1\n'
        box = cut.format('CRYST1', 60, 70, 80, 90, 90, 90)
        self.assertEqual(self.read_cut(box, (0, 0)), whole)
        self.assertEqual(self.read_cut(box, (-60, 0)), whole)
        self.assertEqual(self.read_cut(box, (60, -70)), whole)
        self.assertEqual(self.read_cut(box, (-60, 0), original=box), whole)
        # a triclinic box, its second vector at 60 degrees: (30, 52)
        self.assertEqual(self.read_cut(cut.format('CRYST1', 60, 60, 60, 90, 90, 60), (-30, -51.962)), whole)
        # no box in the file: that of the CG system, as before
        for none in ('', cut.format('CRYST1', 0, 0, 0, 90, 90, 90), cut.format('CRYST1', 1, 1, 1, 90, 90, 90)):
            self.assertEqual(self.read_cut(none, (-500, 0)), whole)

    def test_crystal_is_not_joined_to_the_next_cell(self):
        # residues are missing after the fifth: those behind the gap are 20 A away, their copy in the next cell only 6 A
        cell = 'CRYST1   26.000   70.000   80.000  90.00  90.00  90.00 P 21 21 21    4\n'
        gap = [[round(3.8 * i + (20 if i > 4 else 0), 1), 0.0] for i in range(10)]
        self.assertEqual(self.read_cut(cell.replace('P 21 21 21', 'P 1       '), (20, 0), original=cell), gap)

    def test_residue_numbers_of_the_file(self):
        chains = self.read([(number, 'ALA', {'CB': 'AB'}) for number in (5, 6, 8, 9)])
        self.assertEqual([next(iter(r.values()))['number'] for r in chains[0].values()], [5, 6, 8, 9])
        self.assertEqual(list(chains[0]), [0, 1, 2, 3])

    def test_amber_names(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.g.alt_res_name.clear()
            for library in sorted(os.listdir(os.path.join(ROOT, 'src', 'cg2at_lite', 'fragments'))):
                for name in ('HIS', 'CYS'):
                    top = os.path.join(ROOT, 'src', 'cg2at_lite', 'fragments', library, 'protein', name, name + '.top')
                    if os.path.exists(top):
                        with open(top) as handle:
                            names = handle.read().split('[ ALT_RES ]')[1].split()
                        for other in {'HIS': ('HID', 'HIE', 'HIP'), 'CYS': ('CYX',)}[name]:
                            self.assertIn(other, names, library)


class TestSecondRun(InputFiles):

    def collect(self, c, a=()):
        """collect_input with editconf writing a line"""
        def gromacs(command):
            if not os.path.exists(command[1]):
                self.write(command[1], 'made\n')
        with mock.patch.object(self.gro, 'gromacs', gromacs), mock.patch.object(self.g.args, 'c', c), \
                mock.patch.object(self.g.args, 'gmx', 'gmx'), mock.patch.object(self.g.args, 'a', list(a) or None):
            try:
                self.quietly(self.gro.collect_input)
            finally:
                os.chdir(TMP)

    def test_the_same_files_again(self):
        cg, at = self.write('first.gro', 'frame 1\n'), self.write('ref.pdb', 'structure\n')
        for _ in range(2):
            self.collect(cg, [at])
            self.collect(cg, [at, at])

    def test_a_changed_file_stops(self):
        cg, at = self.write('first.gro', 'frame 1\n'), self.write('ref.pdb', 'structure\n')
        self.collect(cg, [at])
        for c, a in ((cg, self.write('ref2.pdb', 'structure\n')), (self.write('last.gro', 'frame 2\n'), at)):
            with self.assertRaisesRegex(self.InputError, 'new folder'):       # another name
                self.collect(c, [a])
        self.write('ref.pdb', 'corrected\n')
        with self.assertRaisesRegex(self.InputError, 'new folder'):           # the same name
            self.collect(cg, [at])

    def test_two_files_of_the_same_name(self):
        os.makedirs(os.path.join(TMP, 'A'), exist_ok=True)
        cg, at = self.write('model.pdb', 'CG\n'), self.write('A/model.pdb', 'all-atom\n')
        with self.assertRaisesRegex(self.InputError, 'different names'):
            self.collect(cg, [at])

    def test_space_in_the_output_path(self):
        self.folder(os.path.join(TMP, 'my run'))
        with self.assertRaisesRegex(self.InputError, 'space'):
            self.collect(self.write('first.gro', 'frame 1\n'))

    def options(self, **values):
        with mock.patch.multiple(self.g.args, **values):
            self.quietly(self.gen.flags_used)
            os.chdir(TMP)

    def test_refine_options_changed(self):
        self.options(o='none', refine=None)
        self.options(o='all', refine='run.xtc')            # nothing made yet: a run stopped by an error
        self.write(self.g.merged_directory + 'topol_final.top', '')
        self.options(o='de_novo', refine='run.xtc')
        for values in ({'refine': None}, {'refine': 'run.xtc', 'refine_nvt': 7}):
            with self.assertRaisesRegex(self.InputError, 'new folder'):
                self.options(**values)
        self.options(refine='run.xtc')

    def test_refine_added_after_the_protein_topology(self):
        self.options(refine=None)
        self.write(self.g.working_dir + 'PROTEIN/PROTEIN_de_novo_0.itp', '')
        with self.assertRaisesRegex(self.InputError, 'new folder'):
            self.options(refine='run.xtc')

    def test_options_that_change_nothing(self):
        self.write(self.g.merged_directory + 'topol_final.top', '')
        self.options(refine='run.xtc', refine_kmax=500.0)
        self.options(refine='run.xtc', refine_kmax=500)
        # without -refine the other options do nothing
        self.folder(tempfile.mkdtemp(dir=TMP))
        for values in ({}, {'refine_step': 5, 'refine_top': 'top.gro'}, {'refine_top': 'other.gro'}):
            self.options(refine=None, **values)
            self.write(self.g.merged_directory + 'topol_final.top', '')

    def test_refine_left_out(self):
        self.write('top.gro', 'CG\n')            # the path of a file is relative to the start folder
        self.options(refine=TMP + '/run.xtc', refine_top=TMP + '/top.gro')
        self.write(self.g.merged_directory + 'topol_final.top', '')
        with self.assertRaisesRegex(self.InputError, r'\(-refine'):
            self.options(refine=None, refine_top='top.gro')

    def test_supplied_files_changed(self):
        self.options(a=None, pgl=None)
        self.options(a=['one.pdb', 'two.pdb'], pgl='PGL.itp')           # nothing made yet
        self.write(self.g.working_dir + 'PROTEIN/PROTEIN_de_novo_merged.pdb', '')
        self.write(self.g.working_dir + 'PGL/PGL.itp', '')
        self.options(a=['../x/one.pdb', 'two.pdb'], pgl='../PGL.itp')
        for values in ({'a': ['two.pdb', 'one.pdb'], 'pgl': 'PGL.itp'}, {'a': ['one.pdb', 'two.pdb'], 'pgl': 'other.itp'}):
            with self.assertRaisesRegex(self.InputError, 'new folder'):
                self.options(**values)
        self.options(a=None, pgl=None)
        with self.assertRaisesRegex(self.InputError, r'\(-a, -pgl\)|\(-pgl, -a\)'):
            self.options(a=['one.pdb'], pgl='PGL.itp')

    def test_moved_trajectory(self):
        self.write(self.g.merged_directory + 'topol_final.top', '')
        for name in ('a/run.xtc', 'b/run.xtc'):
            self.write(name, 'frames\n')
        self.write('c/run.xtc', 'more frames\n')
        self.options(refine=TMP + '/gone/run.xtc')
        for name in ('a/run.xtc', 'b/../a/run.xtc', 'b/run.xtc'):
            self.options(refine=os.path.join(TMP, name))
        for name in ('c/run.xtc', 'a/other.xtc'):
            with self.assertRaisesRegex(self.InputError, 'new folder'):
                self.options(refine=os.path.join(TMP, name))

    def test_changed_peptidoglycan_topology(self):
        cg, top = self.write('first.gro', 'frame 1\n'), self.write('topol.top', '#include "itp/PGL.itp"\n#include "PGL.itp"\n')
        self.write('itp/PGL.itp', 'layer\n')
        self.write('PGL.itp', 'another\n')
        with mock.patch.object(self.g.args, 'pgl', top):
            for _ in range(2):
                self.collect(cg)
            with open(self.g.input_directory + 'PGL.itp') as handle:
                self.assertEqual(handle.read(), 'layer\n')
            self.write('itp/PGL.itp', 'corrected\n')
            with self.assertRaisesRegex(self.InputError, 'new folder'):
                self.collect(cg)

    def test_final_files_are_those_of_the_last_run(self):
        final = self.g.final_dir + 'final_cg2at_de_novo'
        self.write(final + '.pdb', 'minimised\n')
        self.write(final + '.gro', 'minimised\n')
        with mock.patch.object(self.gro, 'write_final_gro') as made:
            self.gro.write_final(self.write('nvt.pdb', 'NVT\n'), 'final_cg2at_de_novo')
        with open(final + '.pdb') as handle:
            self.assertEqual(handle.read(), 'NVT\n')
        self.assertFalse(os.path.exists(final + '.gro'))
        made.assert_called_once_with(final + '.pdb')


if __name__ == '__main__':
    unittest.main()
