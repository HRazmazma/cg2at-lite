"""-refine keeps the peptide bonds as they were built, and reports the ones that are cis.

The phi/psi restraints of -refine pull towards the trajectory average. Where the last CG frame is far from it (a peptide
turned over), they could be met by turning the peptide bond itself over to cis: in a 4CSK tetramer LEU-GLY-GLY went from
trans to omega -7 and 11 degrees. Every peptide bond now has a restraint too, trans or, where it was built cis, cis.
psi(i) and phi(i+1) change by opposite amounts when a peptide turns. If the shorter ways to both targets have the same
sign, the restraints work against each other, and with omega held the peptide stops halfway. Such a peptide is turned
over in the start model. Needs MDAnalysis and matplotlib (the [refine] extras), no GROMACS.

Run from the repository root with:  python -m unittest discover tests
"""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import MDAnalysis  # noqa: F401
    import matplotlib  # noqa: F401
    HAVE_REFINE = True
except ImportError:
    HAVE_REFINE = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='cg2at_peptide_')
SEQUENCE = ['ALA', 'GLY', 'PRO', 'LEU', 'GLY', 'SER']
OMEGA = [175.0, 5.0, -178.0, -100.0, 30.0]           # bond after each residue; the second is cis before proline
PHI, PSI = -65.0, 140.0


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def place(a, b, c, length, angle, dihedral):
    """the atom bonded to c with this bond length, angle b-c-d and dihedral a-b-c-d"""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    angle, dihedral = np.radians(angle), np.radians(dihedral)
    return c + length * (-np.cos(angle) * bc + np.sin(angle) * np.cos(dihedral) * np.cross(n, bc)
                         + np.sin(angle) * np.sin(dihedral) * n)


def peptide(names=SEQUENCE, omega=OMEGA, phi=None, psi=None, shift=0.0, first=0):
    """[(residue name, residue number, {atom: coordinates})] with these angles; atoms in the order of pdb2gmx"""
    phi, psi = phi or [PHI] * len(names), psi or [PSI] * len(names)
    residues = [{'N': np.array([0.0, 0, 0]), 'CA': np.array([1.46, 0, 0]), 'C': np.array([1.99, 1.43, 0])}]
    for i, turn in enumerate(omega):
        n, ca, c = [residues[-1][atom] for atom in ('N', 'CA', 'C')]
        residues[-1]['O'] = place(n, ca, c, 1.23, 120.0, psi[i] + 180)
        here = {'N': place(n, ca, c, 1.33, 116.0, psi[i])}
        if names[i + 1] != 'PRO':
            here['HN'] = place(ca, c, here['N'], 1.0, 119.0, turn + 180)
        here['CA'] = place(ca, c, here['N'], 1.46, 122.0, turn)
        here['C'] = place(c, here['N'], here['CA'], 1.52, 111.0, phi[i + 1])
        residues.append(here)
    return [(name, first + i, {atom: xyz + [shift, 0, 0] for atom, xyz in r.items()})
            for i, (name, r) in enumerate(zip(names, residues))]


def write_pdb(name, residues):
    path = os.path.join(TMP, name)
    with open(path, 'w') as pdb:
        serial = 0
        pdb.write('CRYST1  100.000  100.000  100.000  90.00  90.00  90.00 P 1           1\n')
        for name, number, atoms in residues:
            for atom, xyz in atoms.items():
                serial += 1
                pdb.write('ATOM  {:5d}  {:<3s} {:>3s} A{:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00           {}\n'.format(
                    serial, atom, name, number, *xyz, atom[0]))
        pdb.write('END\n')
    return path


def dihedral(a, b, c, d):
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return np.degrees(np.arctan2(np.dot(np.cross(n1, n2), b2) / np.linalg.norm(b2), np.dot(n1, n2)))


@unittest.skipUnless(HAVE_REFINE, 'MDAnalysis and matplotlib are not installed')
class TestPeptideBonds(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from cg2at_lite.bin import cg2at_refine, traj_dih_guide
        cls.refine, cls.tdg = cg2at_refine, traj_dih_guide

    @classmethod
    def tearDownClass(cls):
        for name in [m for m in sys.modules if m == 'cg2at_lite' or m.startswith('cg2at_lite.')]:
            del sys.modules[name]

    def write_restraints(self, pdb, names, phi=None, psi=None, loose=(), **options):
        """restraints file for a trajectory with these average angles, and what was printed"""
        n, spread = len(names), np.linspace(-15, 15, 60)
        phi, psi = phi or [PHI] * n, psi or [PSI] * n
        dist = {i + 1: {'resname': name, 'phi': phi[i] + spread * (10 if i in loose else 1) if i else np.array([]),
                        'psi': psi[i] + spread if i < n - 1 else np.array([])} for i, name in enumerate(names)}
        _, _, tdc, _, stats = self.tdg.compute_TDC(dist)
        itp, printed = os.path.join(TMP, 'dihre.itp'), io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.tdg.write_dihedral_restraints(dist, tdc, stats, aa_pdb=pdb, output_itp=itp, **options)
        return itp, printed.getvalue()

    def restraints(self, **options):
        """[(comment, atom numbers, target, dphi, k)] written for the peptide, and what was printed"""
        # phi of the last residue is too flexible for a restraint; its peptide bond is held all the same
        itp, printed = self.write_restraints(write_pdb('aa.pdb', peptide()), SEQUENCE, loose=[5], **options)
        rows, comment = [], ''
        with open(itp) as handle:
            for line in handle:
                if line.startswith(';'):
                    comment = line[1:].strip()
                elif not line.startswith('['):
                    v = line.split()
                    self.assertEqual(v[4], '1')
                    rows.append((comment, tuple(int(x) for x in v[:4]), float(v[5]), float(v[6]), float(v[7])))
        return rows, printed

    def test_every_peptide_bond_is_held_as_built(self):
        rows, printed = self.restraints()
        omega = [row for row in rows if row[0].startswith('OMEGA')]
        number, atoms = 0, []
        for _, _, residue in peptide():
            atoms.append({})
            for atom in residue:
                number += 1
                atoms[-1][atom] = number
        self.assertEqual([row[1] for row in omega],
                         [(a['CA'], a['C'], b['N'], b['CA']) for a, b in zip(atoms, atoms[1:])])
        self.assertEqual([row[2] for row in omega], [180.0, 0.0, 180.0, 180.0, 0.0])
        self.assertEqual({row[4] for row in omega}, {1000.0})
        self.assertIn('Peptide bonds held : 5  (2 cis: GLY1-PRO2, GLY4-SER5)', printed)

    def test_phi_and_psi_are_unchanged_and_it_can_be_turned_off(self):
        rows, _ = self.restraints()
        off, printed = self.restraints(k_omega=0)
        self.assertEqual([row for row in rows if not row[0].startswith('OMEGA')], off)
        self.assertEqual(len(off), 9)
        self.assertIn('Peptide bonds held : 0', printed)

    def angles(self, pdb):
        """[(phi, psi, omega)] of each residue of a file, None where there is none, and the positions of all atoms"""
        residues, last, xyz = [], None, []
        with open(pdb) as handle:
            for line in handle:
                if line.startswith('ATOM'):
                    if line[17:27] != last:
                        residues.append({})
                        last = line[17:27]
                    xyz.append([float(line[k:k + 8]) for k in (30, 38, 46)])
                    residues[-1][line[12:16].strip()] = np.array(xyz[-1])
        out = []
        for i, r in enumerate(residues):
            before, after = residues[i - 1] if i else None, residues[i + 1] if i + 1 < len(residues) else None
            out.append((dihedral(before['C'], r['N'], r['CA'], r['C']) if before else None,
                        dihedral(r['N'], r['CA'], r['C'], after['N']) if after else None,
                        dihedral(r['CA'], r['C'], after['N'], after['CA']) if after else None))
        return out, np.array(xyz)

    def turn(self, names, psi_start, phi_start, psi_target, phi_target, omega=175.0, chains=1, **options):
        """a chain whose peptide after residue 2 starts from other angles than the trajectory average"""
        n = len(names)
        psi, phi = [PSI] * n, [PHI] * n
        psi_mean, phi_mean = list(psi), list(phi)
        psi[2], phi[3], psi_mean[2], phi_mean[3] = psi_start, phi_start, psi_target, phi_target
        one = peptide(names, [175.0, 175.0, omega] + [175.0] * (n - 4), phi, psi)
        itp, _ = self.write_restraints(write_pdb('one.pdb', one), names, phi_mean, psi_mean, **options)
        pdb = write_pdb('all.pdb', sum(([(name, i + c * n, {a: x + [60 * c, 0, 0] for a, x in atoms.items()})
                                         for name, i, atoms in one] for c in range(chains)), []))
        before = self.angles(pdb)
        files = [(itp, c * sum(len(r[2]) for r in one)) for c in range(chains)]
        turned = self.tdg.turn_opposed_peptides(pdb, files)
        return turned, before, self.angles(pdb), (pdb, files)

    def test_peptide_with_opposed_restraints_is_turned_over(self):
        # as SER208-TRP209 of 3W0K: psi from 142 to -25, phi from 65 to -81
        names = ['ALA', 'LEU', 'SER', 'TRP', 'GLY', 'SER']
        turned, before, after, (pdb, files) = self.turn(names, 142, 65, -25, -81, chains=2)
        self.assertEqual(turned, ['SER2-TRP3', 'SER8-TRP9'])
        for k in (2, 8):
            self.assertLess(abs((after[0][k][1] + 25 + 180) % 360 - 180) + abs((after[0][k + 1][0] + 81 + 180) % 360 - 180), 90)
            self.assertAlmostEqual(abs(after[0][k][2]), 175, delta=1)
            self.assertGreater(abs(before[0][k][1] + 25), 160)
        # only C, O, N and HN of the peptide have moved, as one rigid piece, and the file is otherwise the same
        moved = np.nonzero(np.abs(after[1] - before[1]).max(axis=1) > 0.002)[0]
        self.assertEqual(list(moved), [12, 13, 14, 15, 40, 41, 42, 43])
        inside = [np.linalg.norm(x[1][12:16, None] - x[1][None, 12:16], axis=2) for x in (before, after)]
        np.testing.assert_allclose(*inside, atol=0.005)
        self.assertEqual(self.tdg.turn_opposed_peptides(pdb, files), [])
        with open(pdb) as handle:
            text = handle.read().split('\n')
        self.assertEqual({len(line) for line in text if line.startswith('ATOM')}, {78})

    def test_molecule_split_over_the_box_edge(self):
        # mdrun writes every atom inside the box after a minimisation; wherever the edge is, the same peptide is turned
        names = ['ALA', 'LEU', 'SER', 'TRP', 'GLY', 'SER']
        cases = {'turned over': (142, 65, -25, -81, ['SER2-TRP3']), 'as the trajectory': (-31, -75, -25, -81, [])}
        for case, (psi, phi, psi_mean, phi_mean, expected) in cases.items():
            turned, _, whole, (pdb, files) = self.turn(names, psi, phi, psi_mean, phi_mean)
            self.assertEqual(turned, expected)
            with open(os.path.join(TMP, 'one.pdb')) as handle:
                lines = handle.readlines()
            for shift in np.random.default_rng(1).uniform(0, 30, (40, 3)):
                split = os.path.join(TMP, 'split.pdb')
                with open(split, 'w') as handle:
                    for line in lines:
                        if line.startswith('CRYST1'):
                            line = line.replace('100.000', ' 30.000')
                        elif line.startswith('ATOM'):
                            xyz = [(float(line[k:k + 8]) + s) % 30 for k, s in zip((30, 38, 46), shift)]
                            line = line[:30] + '{:8.3f}{:8.3f}{:8.3f}'.format(*xyz) + line[54:]
                        handle.write(line)
                self.assertEqual(self.tdg.turn_opposed_peptides(split, files), expected)
                difference = self.angles(split)[1] - self.angles(pdb)[1] - shift
                np.testing.assert_allclose(difference - 30 * np.round(difference / 30), 0, atol=0.02)
        self.assertEqual(self.refine.find_cis_peptides(split), [])

    def test_unbonded_neighbours_have_no_peptide_bond(self):
        two = write_pdb('two.pdb', peptide() + peptide(shift=60, first=6))
        itp, printed = self.write_restraints(two, SEQUENCE + SEQUENCE)
        self.assertIn('Peptide bonds held : 10 ', printed)
        with open(itp) as handle:
            self.assertNotIn('OMEGA SER5-ALA6', handle.read())

    def test_resumed_run_keeps_the_record(self):
        names = ['ALA', 'LEU', 'SER', 'TRP', 'GLY', 'SER']
        self.turn(names, 142, 65, -25, -81)
        folder = tempfile.mkdtemp(dir=TMP) + '/'
        for name in ('PROTEIN', 'MERGED'):
            os.mkdir(folder + name)
        for name in ('de_novo_0_gmx', 'de_novo_merged'):
            shutil.copy(os.path.join(TMP, 'one.pdb'), folder + 'PROTEIN/PROTEIN_' + name + '.pdb')
        script = '''if True:
            import sys
            import numpy as np
            sys.argv = ['cg2at_lite', '-c', 'x.gro']
            from cg2at_lite.bin import dihres, g_var, traj_dih_guide as tdg
            dihres.tdg = tdg
            g_var.working_dir = %r
            names, spread = %r, np.linspace(-15, 15, 60)
            dist = {i + 1: {'resname': name, 'phi': (-81 if i == 3 else -65) + spread, 'psi': (-25 if i == 2 else 140) + spread}
                    for i, name in enumerate(names)}
            _, _, tdc, _, stats = tdg.compute_TDC(dist)
            dihres.tdc_chains[0] = {'dist': dist, 'tdc': tdc, 'stats': stats}
            dihres.write_restraints()''' % (folder, names)
        texts, logs = [], []
        for _ in range(2):
            run = subprocess.run([sys.executable, '-c', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src')))
            self.assertEqual(run.returncode, 0, run.stdout)
            self.assertIn('Peptides turned over in the start model: SER2-TRP3 (', run.stdout)
            with open(folder + 'PROTEIN/PROTEIN_de_novo_merged.pdb') as handle:
                texts.append(handle.read())
            with open(folder + 'PROTEIN/dihedral_restraints.log') as handle:
                logs.append(handle.read())
            open(folder + 'MERGED/merged_cg2at_de_novo.pdb', 'w').close()
        self.assertEqual(texts[0], texts[1])
        self.assertEqual(logs[0], logs[1])
        self.assertEqual(logs[0].count('Peptides turned over in the start model: SER2-TRP3\n'), 1)

    def test_other_peptides_are_left_alone(self):
        names = ['ALA', 'LEU', 'SER', 'TRP', 'GLY', 'SER']
        cases = {'restraints agree': dict(names=names, psi_start=-31, phi_start=-95, psi_target=130, phi_target=110),
                 'close to the targets': dict(names=names, psi_start=140, phi_start=-65, psi_target=100, phi_target=-120),
                 'turning helps little': dict(names=names, psi_start=141, phi_start=-83, psi_target=-38, phi_target=-72),
                 'before proline': dict(names=names[:3] + ['PRO'] + names[4:], psi_start=142, phi_start=65,
                                        psi_target=-25, phi_target=-81),
                 'built cis': dict(names=names, psi_start=142, phi_start=65, psi_target=-25, phi_target=-81, omega=10.0),
                 'peptide bonds not held': dict(names=names, psi_start=142, phi_start=65, psi_target=-25, phi_target=-81,
                                                k_omega=0)}
        for case, options in cases.items():
            with self.subTest(case):
                turned, before, after, _ = self.turn(**options)
                self.assertEqual(turned, [])
                np.testing.assert_array_equal(before[1], after[1])

    def test_report_lists_cis_peptides(self):
        two = write_pdb('two.pdb', peptide() + peptide(shift=60, first=6))
        cis = self.refine.find_cis_peptides(two, [6, 6])
        self.assertEqual([(name, pro) for name, _, pro in cis],
                         [('A:GLY1-PRO2', True), ('A:GLY4-SER5', False), ('B:GLY7-PRO8', True), ('B:GLY10-SER11', False)])
        for (_, omega, _), built in zip(cis, [5, 30, 5, 30]):
            self.assertAlmostEqual(omega, built, delta=0.2)
        one = write_pdb('one.pdb', peptide())
        self.assertEqual(self.refine.cis_peptide_lines(one, one, None),
                         ['  De novo    : GLY4-SER5 (30°); before proline: GLY1-PRO2 (5°)',
                          '  Restrained : GLY4-SER5 (30°); before proline: GLY1-PRO2 (5°)'])

    def test_report_lists_inverted_centres(self):
        # around a centre at the origin: natural in the order N, C, CB (CA), and CA, OG1, CG2 (CB of THR)
        three = [np.array(v) for v in ([1.4, 0, 0], [0, 1.4, 0], [0.3, 0.3, 1.4])]
        def residue(number, name, shift, ca=1, cb=1):
            n, c, b = [np.array([1, 1, ca])*v for v in three]
            atoms = [('N', n), ('CA', 0*n), ('C', c), ('CB', b)]
            if name == 'THR':       # the CB with its CA straight below, OG1 and CG2 on either side
                side = np.array([0, cb, 0])
                atoms += [('OG1', b+[1.3, 0, 0.5]+side), ('CG2', b+[1.3, 0, 0.5]-side)]
            return [(name, number, {atom: xyz+[shift, 0, 0] for atom, xyz in atoms})]
        box = residue(0, 'ALA', 0) + residue(1, 'ALA', 10, ca=-1) + residue(2, 'THR', 20) + residue(3, 'THR', 30, cb=-1)
        found = self.refine.find_inverted_centres(write_pdb('chiral.pdb', box))
        self.assertEqual(found, ['ALA1 CA', 'THR3 CB'])
        self.assertEqual(self.refine.find_inverted_centres(write_pdb('two_chains.pdb', box), [1, 3]), ['B:ALA1 CA', 'B:THR3 CB'])
        # strained: the CA is just past the plane of N, C and CB. The hydrogen tells if it is inverted
        flat = lambda height: [('ALA', 0, {'N': [1.4, 0, 0], 'CA': [0, 0, 0.1], 'C': [-0.7, 1.2, 0], 'CB': [-0.7, -1.2, 0], 'HA': [0, 0, height]})]
        self.assertEqual(self.refine.find_inverted_centres(write_pdb('strained.pdb', flat(-1))), [])
        self.assertEqual(self.refine.find_inverted_centres(write_pdb('trapped.pdb', flat(1.1))), ['ALA0 CA'])
        good = write_pdb('good.pdb', residue(0, 'ALA', 0))
        self.assertEqual(self.refine.chirality_lines(good, good, None), ['  De novo    : none', '  Restrained : none'])

    def test_standalone_command_does_not_switch_on_the_pipeline_restraints(self):
        # both files restrain the same dihedrals; for a cis proline of the aligned model one says trans, the other cis
        folder = tempfile.mkdtemp(dir=TMP)
        itp = os.path.join(folder, 'PROTEIN_0.itp')
        pipeline = '[ moleculetype ]\n#ifdef DIHEDRALPOSRES\n#include "PROTEIN_0_dihre.itp"\n#endif\n'
        earlier = '\n; earlier version\n#ifdef DIHEDRALPOSRES\n#include "dihedral_restraints.itp"\n#endif\n'
        block = '#ifdef DIHEDRALREFINE\n#include "dihedral_restraints.itp"\n#endif\n'
        for start in (pipeline, pipeline + earlier):
            with open(itp, 'w') as handle:
                handle.write(start)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(self.refine.patch_protein_itp(itp))
                self.assertFalse(self.refine.patch_protein_itp(itp))
                mdps = self.refine.write_mdp_files(folder)
            with open(itp) as handle:
                text = handle.read()
            self.assertTrue(text.startswith(pipeline))
            self.assertEqual((text.count(block), text.count('dihedral_restraints.itp')), (1, 1))
            for mdp in mdps:
                with open(mdp) as handle:
                    defines = [line.split('=')[1].split() for line in handle if line.startswith('define')]
                self.assertEqual(defines, [['-DDIHEDRALREFINE']])


if __name__ == '__main__':
    unittest.main()
