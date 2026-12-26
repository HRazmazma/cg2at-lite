"""A supplied structure too far from the CG must not cost the rest of the run.

Steering the protein to the supplied structure goes through several restraint levels. When one of them failed, the
program looked for the structure of the failed level, which does not exist. No aligned system was written, and the run
then stopped with 'cannot find atomistic protein ... final_cg2at_aligned.pdb', without its RMSD and -refine reports. Now
the last level that worked is used, and if there is none the run carries on without an aligned system. No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENTLE = ['very_low', 'low', 'mid', 'high', 'very_high', 'ultra']


class TestSteerFarReference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='cg2at_steer_')
        os.chdir(cls.tmp)
        sys.argv = ['cg2at', '-c', 'x.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import at_mod_p, g_var, gro
        cls.at_mod_p, cls.g_var, cls.gro = at_mod_p, g_var, gro

    @classmethod
    def tearDownClass(cls):
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.folder = tempfile.mkdtemp(dir=self.tmp) + os.sep
        self.g_var.working_dir = self.folder
        self.g_var.merged_directory = self.folder + 'MERGED/'
        self.g_var.final_dir = self.folder + 'FINAL/'
        os.makedirs(self.g_var.merged_directory)
        os.makedirs(self.g_var.final_dir)

    def align(self, rmsd, fails):
        """create_aligned with an RMSD to the CG, and levels that fail: (levels run with the structure they start from,
        contents of final_cg2at_aligned.pdb or None, what is printed)"""
        ran, steer_dir = [], self.g_var.merged_directory + 'STEER/'

        def steer(protein_type, level, start, first=False):
            os.makedirs(steer_dir, exist_ok=True)
            ran.append((level, os.path.basename(start), first))
            if fails(level, len(ran)):
                return True
            with open(steer_dir + 'merged_cg2at_aligned_steer_' + level + '.pdb', 'w') as out:
                out.write(level)
            return False

        out, gro = io.StringIO(), self.gro
        with contextlib.redirect_stdout(out), mock.patch.object(gro, 'steer_to_aligned', steer), \
                mock.patch.object(gro.at_mod, 'merge_system_pdbs'), mock.patch.object(gro, 'write_final_gro'), \
                mock.patch.object(gro.read_in, 'read_in_atomistic', return_value=({}, 1)), \
                mock.patch.object(gro.at_mod_p, 'cg_chain_lengths', return_value=[1]), \
                mock.patch.object(gro.at_mod_p, 'RMSD_measure_de_novo', return_value={0: 1.0, 1: rmsd}):
            gro.create_aligned()
        final = self.g_var.final_dir + 'final_cg2at_aligned.pdb'
        if not os.path.exists(final):
            return ran, None, out.getvalue()
        with open(final) as pdb:
            return ran, pdb.read(), out.getvalue()

    def test_near_reference_uses_three_levels(self):
        ran, final, printed = self.align(1.0, lambda level, n: False)
        self.assertEqual([level for level, _, _ in ran], ['low', 'high', 'ultra'])
        self.assertEqual([start for _, start, _ in ran], ['checked_ringed_lipid_de_novo', 'merged_cg2at_aligned_steer_low',
                                                          'merged_cg2at_aligned_steer_high'])
        self.assertEqual([first for _, _, first in ran], [True, False, False])
        self.assertEqual(final, 'ultra')
        self.assertNotIn('WARNING', printed)

    def test_far_reference_uses_the_last_level_that_worked(self):
        ran, final, printed = self.align(13.5, lambda level, n: level == 'mid')
        self.assertEqual([level for level, _, _ in ran], ['very_low', 'low', 'mid'])
        self.assertEqual(final, 'low')
        self.assertIn('Steering to aligned failed at: mid', printed)
        self.assertIn('WARNING', printed)
        self.assertIn('2 of 6', printed)

    def test_far_reference_without_any_level(self):
        ran, final, printed = self.align(13.5, lambda level, n: True)
        self.assertEqual([level for level, _, _ in ran], ['very_low'])
        self.assertIsNone(final)
        self.assertIn('there is no aligned system', printed)

    def test_gentle_levels_after_a_failure(self):
        ran, final, printed = self.align(1.0, lambda level, n: n == 2)
        self.assertEqual([level for level, _, _ in ran], ['low', 'high'] + GENTLE)
        self.assertEqual(ran[2], ('very_low', 'checked_ringed_lipid_de_novo', True))
        self.assertEqual(final, 'ultra')
        self.assertIn('Restarting with gentler restraints', printed)
        self.assertNotIn('WARNING', printed)

    def test_gentle_levels_fail_too(self):
        ran, final, printed = self.align(1.0, lambda level, n: level == 'high')
        self.assertEqual([level for level, _, _ in ran], ['low', 'high', 'very_low', 'low', 'mid', 'high'])
        self.assertEqual(final, 'mid')
        self.assertIn('3 of 6', printed)

    def test_rmsd_report_without_an_aligned_system(self):
        p, g_var = self.at_mod_p, self.g_var
        read = []

        def read_in(name, lengths):
            read.append(os.path.basename(name))
            return {}, 1

        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(p.read_in, 'read_in_atomistic', read_in), \
                mock.patch.object(p, 'cg_chain_lengths', return_value=[1]), \
                mock.patch.object(p, 'RMSD_measure_de_novo', return_value={0: 1.25}), \
                mock.patch.object(p, 'RMSD_measure_aligned', return_value={0: ['0.1']}), \
                mock.patch.object(g_var, 'system', {'PROTEIN': 1}), mock.patch.object(g_var, 'cg_residues', {'PROTEIN': {}}), \
                mock.patch.object(g_var, 'user_at_input', True, create=True), \
                mock.patch.object(g_var, 'args', SimpleNamespace(o='all')):
            p.write_RMSD()
            with open(g_var.final_dir + 'structure_quality.dat') as quality:
                without = quality.read()
            open(g_var.final_dir + 'final_cg2at_aligned.pdb', 'w').close()
            p.write_RMSD()
            with open(g_var.final_dir + 'structure_quality.dat') as quality:
                both = quality.read()
        self.assertEqual(read, ['final_cg2at_de_novo.pdb', 'final_cg2at_de_novo.pdb', 'final_cg2at_aligned.pdb'])
        self.assertIn('1.25', without)
        self.assertNotIn('Aligned', without)
        self.assertIn('Aligned', both)


if __name__ == '__main__':
    unittest.main()
