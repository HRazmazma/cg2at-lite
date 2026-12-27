#!/usr/bin/env python3
"""
Trajectory-guided backbone dihedral restraints (TDC method) built into the
CG2AT pipeline.  Enabled with -refine <CG trajectory>.

    1. compute_tdc()       φ/ψ distributions are read from the CG trajectory
                           (new Martini 3 N/CA/C/O backbone), split into the
                           same protein chains as CG2AT, and scored by
                           Trajectory Dihedral Confidence (TDC).
    2. write_restraints()  after pdb2gmx, one PROTEIN_<chain>_dihre.itp is
                           written per chain with molecule-local atom indices.
                           PROTEIN_<chain>.itp includes it under
                           #ifdef DIHEDRALPOSRES (see gro.convert_topology).
    3. gro.run_nvt()       the de novo NVT is run with -DDIHEDRALPOSRES.
    4. report()            Ramachandran quality, plots and a TDC B-factor PDB
                           are written to FINAL.

The TDC scoring, restraint writer and Ramachandran analysis are reused from
traj_dih_guide.py and cg2at_refine.py (Hafez Razmazma).
"""

import os
import contextlib
import numpy as np
from cg2at_lite.bin import g_var, at_mod_p
from cg2at_lite.bin.exceptions import InputError

mda, tdg, refine = None, None, None   ## heavy optional dependencies, imported in check_input()
tdc_chains = {}  ## tdc_chains[chain] = {'dist':..., 'tdc':..., 'stats':...}


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(g_var.start_dir, path)


def check_input():
#### validates -refine flags and imports MDAnalysis before any work is done
    global mda, tdg, refine
    args = g_var.args
    if args.refine is None:
        return
    if args.o not in ['all', 'de_novo']:
        raise InputError('-refine applies dihedral restraints during the de novo NVT, '
                         'so requires -o all or -o de_novo (not -o '+args.o+')')
    try:
        import MDAnalysis as mda
        from cg2at_lite.bin import traj_dih_guide as tdg
        from cg2at_lite.bin import cg2at_refine as refine
    except ImportError as exc:
        raise InputError('-refine requires MDAnalysis and matplotlib ('+str(exc)+').\n'
                         'Install them with: pip install "CG2AT-lite[refine]"')
    args.refine = _abs(args.refine)
    args.refine_top = _abs(args.refine_top if args.refine_top is not None else args.c)
    for flag, file_name in [('-refine', args.refine), ('-refine_top', args.refine_top)]:
        if not os.path.exists(file_name):
            raise InputError('cannot find '+flag+' file: '+file_name)


def _cg_chains():
#### CG resnames per protein chain, in the order CG2AT built them
    chains = {}
    for chain in sorted(g_var.coord_atomistic):
        chains[chain] = []
        for resid in g_var.coord_atomistic[chain]:
            beads = g_var.cg_residues['PROTEIN'][resid]
            chains[chain].append(beads[next(iter(beads))]['residue_name'])
    return chains


def _backbone_residues(universe):
#### residues carrying the new Martini 3 N, CA and C backbone sites
    residues = [res for res in universe.residues
                if all(name in res.atoms.names for name in ['N', 'CA', 'C'])]
    if len(residues) == 0:
        if 'BB' in universe.atoms.names:
            raise InputError('-refine requires the new Martini 3 backbone (N, CA, C, O beads); '
                             'the trajectory topology only contains single BB beads')
        raise InputError('no protein backbone (N, CA, C) found in: '+g_var.args.refine_top)
    return residues


def _extract_phi_psi(universe, chains):
#### φ/ψ per frame for every chain, no dihedrals across chain breaks. The trajectory is read once for all chains: one of
#### a whole system can be many GB
    from MDAnalysis.lib.distances import calc_dihedrals
    def index(name, res_list):
        return [res.atoms.select_atoms('name '+name)[0].index for res in res_list]
    phi_atoms, psi_atoms = [[], [], [], []], [[], [], [], []]
    for residues in chains:
        n, ca, c = (index(name, residues) for name in ['N', 'CA', 'C'])
        for atoms, part in zip(phi_atoms, [c[:-1], n[1:], ca[1:], c[1:]]):
            atoms.extend(part)
        for atoms, part in zip(psi_atoms, [n[:-1], ca[:-1], c[:-1], n[1:]]):
            atoms.extend(part)
    phi_atoms, psi_atoms = np.array(phi_atoms, dtype=int), np.array(psi_atoms, dtype=int)
    args = g_var.args
    start, stop = 0, None
    if args.refine_b > 0 or args.refine_e >= 0:
        times = np.array([ts.time for ts in universe.trajectory])
        start = 0 if args.refine_b <= 0 else int(np.searchsorted(times, args.refine_b))
        stop = None if args.refine_e < 0 else int(np.searchsorted(times, args.refine_e, side='right'))
    phi, psi = [], []
    for ts in universe.trajectory[start:stop:args.refine_step]:
        pos = ts.positions
        phi.append(calc_dihedrals(*pos[phi_atoms], box=ts.dimensions))
        psi.append(calc_dihedrals(*pos[psi_atoms], box=ts.dimensions))
    n_frames = len(phi)
    phi, psi = (np.degrees(np.array(angle)).reshape(n_frames, phi_atoms.shape[1]) for angle in [phi, psi])
    dists, k = [], 0
    for residues in chains:
        dist = {i+1: {'resname': res.resname, 'phi': np.array([]), 'psi': np.array([])} for i, res in enumerate(residues)}
        for i in range(1, len(residues)):
            dist[i+1]['phi'], dist[i]['psi'] = phi[:, k], psi[:, k]
            k += 1
        dists.append(dist)
    return dists, n_frames


def compute_tdc():
#### reads the CG trajectory and scores every protein chain
    args = g_var.args
    print('\nReading CG trajectory for dihedral restraints: '+args.refine)
    try:
        universe = mda.Universe(args.refine_top, args.refine)
    except Exception as exc:
        raise InputError('cannot load CG trajectory with topology '+args.refine_top+': '+str(exc)+
                         '\nIf -c is not the trajectory topology, supply it with -refine_top')
    residues = _backbone_residues(universe)
    cg_chains = _cg_chains()
    n_cg = sum(len(resnames) for resnames in cg_chains.values())
    if len(residues) != n_cg:
        raise InputError('CG trajectory has '+str(len(residues))+' backbone residues but the CG input has '+
                         str(n_cg)+' protein residues. Use -refine_top to supply the trajectory topology')
    log = g_var.working_dir+'PROTEIN/TDC_scores.dat'
    pos, n_conf = 0, {'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}
    chain_residues = {}
    for chain, resnames in cg_chains.items():
        chain_residues[chain] = residues[pos:pos+len(resnames)]
        pos += len(resnames)
    dists, n_frames = _extract_phi_psi(universe, list(chain_residues.values()))
    with open(log, 'w') as log_out:
        for (chain, resnames), dist in zip(cg_chains.items(), dists):
            chain_res = chain_residues[chain]
            mismatch = sum(1 for res, resname in zip(chain_res, resnames) if res.resname != resname)
            if mismatch and args.v >= 1:
                print('Chain '+str(chain)+': '+str(mismatch)+' residue names differ between trajectory and CG input')
            global_tdc, global_weight, tdc, weight, stats = tdg.compute_TDC(dist)
            tdc_chains[chain] = {'dist': dist, 'tdc': tdc, 'stats': stats}
            for value in tdc.values():
                n_conf['HIGH' if value >= 70 else 'MEDIUM' if value >= args.refine_tdc else 'LOW'] += 1
            log_out.write('\nChain '+str(chain)+'\n')
            with contextlib.redirect_stdout(log_out):
                tdg.print_TDC_table(dist, tdc, weight, stats, global_tdc, global_weight)
    all_tdc = [value for chain in tdc_chains.values() for value in chain['tdc'].values()]
    print('{0} frames, {1} chains, global TDC {2:.1f}/100'.format(n_frames, len(tdc_chains), np.mean(all_tdc)))
    print('Residues HIGH (TDC>=70): {0}  MEDIUM: {1}  LOW (TDC<{2:.0f}, unrestrained): {3}'.format(
          n_conf['HIGH'], n_conf['MEDIUM'], args.refine_tdc, n_conf['LOW']))
    if n_frames < tdg.MIN_SAMPLES_UNIMODAL:
        print('WARNING: phi and psi are restrained only with {0} frames or more, so -refine will not restrain any. Use a '
              'smaller -refine_step (now {1}) or a longer trajectory'.format(tdg.MIN_SAMPLES_UNIMODAL, args.refine_step))
    print('Per-residue TDC scores saved in: '+log)


def write_restraints():
#### one dihedral restraint itp per chain, indexed on the de novo pdb2gmx output
    args = g_var.args
    log = g_var.working_dir+'PROTEIN/dihedral_restraints.log'
    total, turned = 0, 'Peptides turned over in the start model: '
#### a resumed run starts from the model of the first one, where they are turned already
    earlier = [line for line in open(log) if line.startswith(turned)] if os.path.exists(log) else []
    with open(log, 'w') as log_out, contextlib.redirect_stdout(log_out):
        for chain, data in tdc_chains.items():
            print('\nChain '+str(chain))
            total += tdg.write_dihedral_restraints(
                data['dist'], data['tdc'], data['stats'],
                aa_pdb=g_var.working_dir+'PROTEIN/PROTEIN_de_novo_'+str(chain)+'_gmx.pdb',
                output_itp=g_var.working_dir+'PROTEIN/PROTEIN_'+str(chain)+'_dihre.itp',
                k_max=args.refine_kmax, sigma=args.refine_sigma,
                tdc_low=args.refine_tdc, fixed_dphi=args.refine_dphi, k_omega=args.refine_komega)
#### peptides that the restraints would pull two ways are turned over in the merged protein, before its minimisation
    itp_files, atoms = [], 0
    for chain in tdc_chains:
        itp_files.append((g_var.working_dir+'PROTEIN/PROTEIN_'+str(chain)+'_dihre.itp', atoms))
        with open(g_var.working_dir+'PROTEIN/PROTEIN_de_novo_'+str(chain)+'_gmx.pdb') as pdb:
            atoms += sum(line.startswith('ATOM') for line in pdb)
    if not os.path.exists(g_var.working_dir+'MERGED/merged_cg2at_de_novo.pdb'):
        peptides = tdg.turn_opposed_peptides(g_var.working_dir+'PROTEIN/PROTEIN_de_novo_merged.pdb', itp_files)
        if peptides:
            earlier = [turned+', '.join(peptides)+'\n']
    if earlier:
        with open(log, 'a') as log_out:
            log_out.write('\n'+earlier[0])
        print(earlier[0].strip()+' (the other way round in most of the trajectory than in the last CG frame)')
    print('Wrote '+str(total)+' backbone dihedral restraints across '+str(len(tdc_chains))+' chains (details: '+log+')')


def report():
#### Ramachandran quality of the minimised de novo vs the restrained NVT output
    final = g_var.final_dir
    before = g_var.merged_directory+'checked_ringed_lipid_de_novo.pdb'
    after = final+'final_cg2at_de_novo.pdb'
    aligned = final+'final_cg2at_aligned.pdb' if os.path.exists(final+'final_cg2at_aligned.pdb') else None
    if not os.path.exists(after):
        print('Cannot find '+after+', skipping dihedral restraint report')
        return
    print('\n{0:-<100}\n{1:^100}\n{0:-<100}'.format('', 'Trajectory-guided dihedral restraints (TDC)'))
    print('"De novo" = minimised fragment fit before NVT; "Restrained" = final_cg2at_de_novo.pdb\n')

    combined, pos = {}, 0
    for data in tdc_chains.values():
        for resid in sorted(data['tdc']):
            combined[pos] = data['tdc'][resid]
            pos += 1
    refine.write_tdc_bfactor_pdb(after, combined, final+'final_cg2at_de_novo_TDC.pdb')

    chain_lengths = at_mod_p.cg_chain_lengths()
    cg_ref = g_var.input_directory+'CG_INPUT.pdb'
    rmsd_data = refine.print_rmsd_report(before, aligned, after, cg_ref if os.path.exists(cg_ref) else None,
                                         chain_lengths)

    Z, phi_bins, psi_bins = refine._load_mda_reference()
    rama500 = {}
    rama500_dir = refine._find_rama500_dir()
    if rama500_dir:
        for key, cfg in refine._RAMA500_SETTINGS.items():
            if not os.path.exists(os.path.join(rama500_dir, cfg['filename'])):
                continue
            Z_r, mid = refine._load_rama500_file(os.path.join(rama500_dir, cfg['filename']))
            rama500[key] = (Z_r, mid, cfg['levels'])

    def assess(pdb):
        if pdb is None:
            return None, None, None
        return (refine.assess_ramachandran(pdb, Z, phi_bins, psi_bins, rama500.get('general'), chain_lengths),
                refine.assess_ramachandran_gly(pdb, rama500.get('gly'), chain_lengths),
                refine.assess_ramachandran_pro(pdb, rama500.get('pro'), chain_lengths))

    dn, rest, al = assess(before), assess(after), assess(aligned)
    for label, idx in [('General', 0), ('GLY', 1), ('PRO', 2)]:
        refine.print_rama_summary('De novo — '+label, dn[idx])
        refine.print_rama_summary('Restrained — '+label, rest[idx])
        if al[idx]:
            refine.print_rama_summary('Aligned — '+label, al[idx])
    cis_lines = refine.cis_peptide_lines(before, after, aligned, chain_lengths)
    chiral_lines = refine.chirality_lines(before, after, aligned, chain_lengths)
    print('\n  Cis peptide bonds\n'+'\n'.join(cis_lines))
    print('\n  Inverted centres\n'+'\n'.join(chiral_lines))
    refine.write_quality_dat(final+'structure_quality_restrained.dat', dn[0], rest[0], al[0],
                             dn[1], rest[1], al[1], stats_pro_dn=dn[2], stats_pro_rest=rest[2],
                             stats_pro_al=al[2], rmsd_data=rmsd_data, cis_lines=cis_lines,
                             chiral_lines=chiral_lines)
    refine.plot_ramachandran(before, after, aligned, final+'ramachandran_restrained.png',
                             Z=Z, phi_bins=phi_bins, psi_bins=psi_bins,
                             rama500_general_data=rama500.get('general'))
    refine.plot_ramachandran_gly_pro(before, after, aligned, final+'ramachandran_gly_pro_restrained.png',
                                     rama500_gly_data=rama500.get('gly'), rama500_pro_data=rama500.get('pro'))
    print('\nDihedral restraint outputs saved in '+final+':')
    print('  structure_quality_restrained.dat, ramachandran_restrained.png,')
    print('  ramachandran_gly_pro_restrained.png, final_cg2at_de_novo_TDC.pdb (TDC in B-factor column)')
