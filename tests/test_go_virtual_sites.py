"""Go-model virtual sites in the CG input are ignored.

martinize2 -go adds a virtual site per residue, on top of a backbone bead and listed after the molecule's last
residue: CA beside the single BB bead, VS (-go-atomname VS) beside the N/CA/C/O backbone. No fragment has these beads,
and CG2AT stopped with "The bead VS is missing from the fragment library". No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_go_')

HIGH_RES = ('N', 'CA', 'C', 'O', 'SC1')
SINGLE_BEAD = ('BB', 'SC1')


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def protein(beads, numbers, site=None):
    """one CG molecule of ALA as martinize2 lists it: [(residue number, residue name, bead)], Go sites last"""
    records = [(number, 'ALA', bead) for number in numbers for bead in beads]
    return records + ([(number, 'ALA', site) for number in numbers] if site else [])


class TestGoVirtualSites(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # g_var reads the command line when it is first imported
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'cg.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import at_mod, g_var, read_in
        from cg2at_lite.bin.exceptions import FragmentNotFoundError
        cls.at_mod, cls.g_var, cls.read_in = at_mod, g_var, read_in
        cls.FragmentNotFoundError = FragmentNotFoundError

    @classmethod
    def tearDownClass(cls):
        # drop the package so another test module importing it reads its own command line
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)

    def read(self, records, fragment, swap=None):
        """cg_residues, and the original residue number of each, of a CG file with these beads"""
        g_var = self.g_var
        directory = tempfile.mkdtemp(dir=TMP) + os.sep
        gro, pdb, resid, previous = [], [], -1, None
        for n, (number, resname, bead) in enumerate(records, 1):
            if (number, resname) != previous:
                resid, previous = resid + 1, (number, resname)      # editconf -resnr 0
            gro.append('{:5d}{:<5}{:>5}{:5d}{:8.3f}{:8.3f}{:8.3f}\n'.format(number, resname, bead, n, n / 10, 0, 0))
            pdb.append('ATOM  {:5d} {:<4} {:<4} {:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n'.format(
                n, ' ' + bead, resname, resid, n, 0, 0))
        with open(directory + 'cg.gro', 'w') as f:
            f.write('go\n{:5d}\n'.format(len(gro)) + ''.join(gro) + '  50.0 50.0 50.0\n')
        with open(directory + 'CG_INPUT.pdb', 'w') as f:
            f.write('CRYST1  500.000  500.000  500.000  90.00  90.00  90.00 P 1           1\n' + ''.join(pdb))
        g_var.input_directory = directory
        g_var.p_residues, g_var.sol_residues, g_var.ion_residues = ['ALA'], ['W'], ['CA', 'NA']
        g_var.np_residues, g_var.o_residues, g_var.alt_res_name, g_var.hydration = [], [], {}, {}
        g_var.res_top = {'ALA': {'GROUPS': {bead: n for n, bead in enumerate(fragment, 1)}}}
        g_var.swap_dict = swap or {}
        g_var.cg_residues, g_var.cg_input_resid = {}, {}
        with contextlib.redirect_stdout(io.StringIO()) as self.output:
            self.read_in.read_initial_cg_pdb()
        return {kind: [list(beads) for beads in g_var.cg_residues[kind].values()] for kind in g_var.cg_residues}, \
            list(g_var.cg_input_resid.values())

    def test_same_as_without_go_sites(self):
        water = [(1, 'W', 'W'), (2, 'W', 'W')]
        for beads, site in ((HIGH_RES, 'VS'), (SINGLE_BEAD, 'CA'), (SINGLE_BEAD, 'VS')):
            for rest in (water, []):        # Go sites within the file, and at its end
                with self.subTest(beads=beads, site=site, water=bool(rest)):
                    plain = self.read(protein(beads, [1, 2, 3]) + rest, beads)
                    self.assertNotIn('virtual sites', self.output.getvalue())
                    self.assertEqual(self.read(protein(beads, [1, 2, 3], site) + rest, beads), plain)
                    self.assertIn('Ignored 3 Go-model virtual sites', self.output.getvalue())
                    self.assertEqual(plain[0]['PROTEIN'], [list(beads)] * 3)

    def test_chains_keep_their_numbering(self):
        # the restart of the numbering is what marks the chain break between close ends
        records = protein(HIGH_RES, [1, 2, 3], 'VS') + protein(HIGH_RES, [1, 2], 'VS')
        residues, numbers = self.read(records, HIGH_RES)
        self.assertEqual(len(residues['PROTEIN']), 5)
        self.assertEqual(numbers, [1, 2, 3, 1, 2])

    def test_sites_listed_within_their_residue(self):
        records = [(number, 'ALA', bead) for number in (1, 2) for bead in SINGLE_BEAD[:1] + ('CA',) + SINGLE_BEAD[1:]]
        self.assertEqual(self.read(records, SINGLE_BEAD)[0]['PROTEIN'], [list(SINGLE_BEAD)] * 2)

    def test_calcium_ion_is_kept(self):
        records = protein(SINGLE_BEAD, [1, 2], 'CA') + [(3, 'ION', 'CA'), (4, 'CA', 'CA')]
        residues = self.read(records, SINGLE_BEAD)[0]
        self.assertEqual(residues['CA'], [['CA'], ['CA']])

    def test_other_unknown_bead_is_still_an_error(self):
        residues = self.read(protein(HIGH_RES + ('XX',), [1]), HIGH_RES)[0]
        self.assertIn('XX', residues['PROTEIN'][0])
        with self.assertRaises(self.FragmentNotFoundError):
            self.at_mod.sanity_check_beads(list(HIGH_RES), residues['PROTEIN'][0], 'ALA')

    def test_skipped_last_residue_does_not_drop_the_one_before(self):
        swap = {'NA': {'NA:SKIP': {'resid': 'ALL'}}}
        residues = self.read(protein(SINGLE_BEAD, [1, 2]) + [(1, 'W', 'W'), (2, 'W', 'W'), (3, 'NA', 'NA')],
                             SINGLE_BEAD, swap)[0]
        self.assertEqual(residues['W'], [['W'], ['W']])


if __name__ == '__main__':
    unittest.main()
