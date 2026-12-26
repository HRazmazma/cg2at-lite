"""-refine says so when the trajectory has too few frames to restrain anything.

phi and psi are restrained only with 30 frames or more. With the default stride of 10 a trajectory of fewer than 300
frames got none, and the only sign was 'Wrote 0 backbone dihedral restraints'. No GROMACS needed.

Run from the repository root with:  python -m unittest discover tests
"""

import contextlib
import importlib.util
import io
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_frames_')
HAVE_REFINE = all(importlib.util.find_spec(name) for name in ('MDAnalysis', 'matplotlib'))


@unittest.skipUnless(HAVE_REFINE, 'MDAnalysis and matplotlib are not installed')
class TestFewFrames(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.chdir(TMP)
        sys.argv = ['cg2at', '-c', 'x.gro', '-fg', 'martini_3-0_charmm36']
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import dihres, g_var, traj_dih_guide
        cls.dihres, cls.g_var = dihres, g_var
        dihres.tdg = traj_dih_guide

    @classmethod
    def tearDownClass(cls):
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]
        os.chdir(ROOT)
        shutil.rmtree(TMP, ignore_errors=True)

    def printed(self, frames):
        os.makedirs(os.path.join(TMP, 'PROTEIN'), exist_ok=True)
        self.g_var.working_dir = TMP + os.sep
        self.g_var.args = SimpleNamespace(refine='cg.xtc', refine_top='cg.gro', refine_tdc=40, refine_step=10, v=0)
        spread = np.linspace(-10, 10, frames)
        dist = {i: {'resname': 'ALA', 'phi': spread - 60, 'psi': spread - 45} for i in range(1, 5)}
        out, d = io.StringIO(), self.dihres
        with contextlib.redirect_stdout(out), mock.patch.object(d, 'mda', mock.Mock()), \
                mock.patch.object(d, '_backbone_residues', return_value=[SimpleNamespace(resname='ALA')] * 4), \
                mock.patch.object(d, '_cg_chains', return_value={0: ['ALA'] * 4}), \
                mock.patch.object(d, '_extract_phi_psi', return_value=([dist], frames)):
            d.compute_tdc()
        return out.getvalue()

    def test_warning_below_30_frames(self):
        self.assertIn('smaller -refine_step (now 10)', self.printed(29))
        self.assertNotIn('WARNING', self.printed(30))

    def test_trajectory_is_read_once_for_all_chains(self):
        import MDAnalysis as mda
        from MDAnalysis.coordinates.memory import MemoryReader
        from MDAnalysis.lib.distances import calc_dihedrals
        n_frames, lengths, reads = 7, [4, 1, 3], []
        n_res = sum(lengths)
        universe = mda.Universe.empty(4*n_res, n_residues=n_res, atom_resindex=np.repeat(np.arange(n_res), 4), trajectory=True)
        universe.add_TopologyAttr('name', ['N', 'CA', 'C', 'O']*n_res)
        universe.add_TopologyAttr('resname', ['ALA']*n_res)
        xyz = np.random.default_rng(1).uniform(0, 30, (n_frames, 4*n_res, 3)).astype('float32')
        universe.load_new(xyz, format=MemoryReader, dimensions=np.array([30, 30, 30, 90, 90, 90], dtype='float32'))
        ends = np.cumsum([0]+lengths)
        chains = [list(universe.residues[a:b]) for a, b in zip(ends, ends[1:])]
        self.g_var.args = SimpleNamespace(refine_b=0, refine_e=-1, refine_step=2)
        read = MemoryReader._read_frame
        with mock.patch.object(MemoryReader, '_read_frame', lambda reader, i: reads.append(i) or read(reader, i)):
            dists, used = self.dihres._extract_phi_psi(universe, chains)
        self.assertEqual(used, 4)
        self.assertLessEqual(len(reads), 5)   # the four frames, and the rewind
        box = [30, 30, 30, 90, 90, 90]
        for start, length, dist in zip(ends, lengths, dists):
            self.assertEqual(len(dist), length)
            self.assertEqual((len(dist[1]['phi']), len(dist[length]['psi'])), (0, 0))
            for i in range(1, length):
                b = 4*(start+i)   # first atom of residue i+1 of this chain
                phi = np.degrees([calc_dihedrals(f[b-2], f[b], f[b+1], f[b+2], box=box) for f in xyz[::2]])
                psi = np.degrees([calc_dihedrals(f[b-4], f[b-3], f[b-2], f[b], box=box) for f in xyz[::2]])
                np.testing.assert_allclose(dist[i+1]['phi'], phi, atol=1e-3)
                np.testing.assert_allclose(dist[i]['psi'], psi, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
