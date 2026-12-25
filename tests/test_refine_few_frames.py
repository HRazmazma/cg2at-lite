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
                mock.patch.object(d, '_extract_phi_psi', return_value=(dist, frames)):
            d.compute_tdc()
        return out.getvalue()

    def test_warning_below_30_frames(self):
        self.assertIn('smaller -refine_step (now 10)', self.printed(29))
        self.assertNotIn('WARNING', self.printed(30))


if __name__ == '__main__':
    unittest.main()
