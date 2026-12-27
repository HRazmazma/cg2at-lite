#!/usr/bin/env python3

import os, sys
import heapq
import difflib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from cg2at_lite.bin import gen, g_var, at_mod, read_in
from cg2at_lite.bin.exceptions import CG2ATError, InputError, TopologyError

def build_multi_residue_atomistic_system(cg_residues, sys_type):   
#### initisation of counters
    chain_count=0
    coord_atomistic={}
    g_var.seq_cg={sys_type:{}}
    g_var.ter_res={sys_type:{}}
    gen.mkdir_directory(g_var.working_dir+sys_type)  ### make and change to protein directory
#### for each residue in protein
    residue_type={}
    residue_type_mass={}
    new_chain = True
    for cg_residue_id, residue_number in enumerate(cg_residues[sys_type]):

        gen.print_progress('Converting ' + sys_type, cg_residue_id + 1, len(cg_residues[sys_type]))
        resname = cg_residues[sys_type][residue_number][next(iter(cg_residues[sys_type][residue_number]))]['residue_name']
        if new_chain: 
            if chain_count not in coord_atomistic:
                if sys_type == 'PROTEIN':
                    g_var.backbone_coords[chain_count]=[]
                coord_atomistic[chain_count]={}
                g_var.seq_cg[sys_type][chain_count]=[]
                g_var.ter_res[sys_type][chain_count]=[resname, False]
            new_chain = False
        coord_atomistic[chain_count][residue_number]={}
        frag_location=gen.fragment_location(resname) ### get fragment location from database
        residue_type[resname], residue_type_mass[resname] = at_mod.get_atomistic(frag_location)
        g_var.seq_cg[sys_type] = add_to_sequence(g_var.seq_cg[sys_type], resname, chain_count)
        new_chain = False
        for group in residue_type[resname]:
            for key in list(residue_type[resname][group].keys()):
                if key not in cg_residues[sys_type][residue_number]:
                    del residue_type[resname][group][key]
            if any(residue_type[resname][group].values()):     #### skips a group of empty virtual-site beads
                center, at_frag_centers, cg_frag_centers, group_fit = at_mod.rigid_fit(residue_type[resname][group], residue_type_mass[resname], residue_number, cg_residues[sys_type][residue_number])
                at_connect, cg_connect = at_mod.connectivity(cg_residues[sys_type][residue_number], at_frag_centers, cg_frag_centers, group_fit, group)
                for group_bead in group_fit:
                    if group_bead in g_var.res_top[resname]['CONNECT']:
                        at_connect, cg_connect, new_chain = at_mod.BB_connectivity(at_connect,cg_connect, cg_residues[sys_type], group_fit[group_bead], residue_number, group_bead, resname)
                        if sys_type == 'PROTEIN':
                            # New Martini 3 (explicit backbone N/CA/C/O): use CA, append once per residue
                            # Old Martini 3 (single BB bead): append BB coord as before
                            if 'CA' in cg_residues[sys_type][residue_number]:
                                if group_bead == 'N':
                                    g_var.backbone_coords[chain_count].append(np.append(cg_residues[sys_type][residue_number]['CA']['coord'], 1))
                            else:
                                g_var.backbone_coords[chain_count].append(np.append(cg_residues[sys_type][residue_number][group_bead]['coord'], 1))
                xyz_rot_apply = at_mod.get_rotation(cg_connect, at_connect, center, resname, group, residue_number)
                coord_atomistic[chain_count] = at_mod.apply_rotations(coord_atomistic[chain_count],residue_number, group_fit, center, xyz_rot_apply)
        if new_chain:
            g_var.ter_res[sys_type][chain_count][1] = resname
            chain_count+=1

    gen.finish_progress('Converting ' + sys_type, len(cg_residues[sys_type]))
    print('Completed initial conversion of '+sys_type+'\n')
    g_var.system[sys_type]=chain_count
    if sys_type == 'PROTEIN':
        for chain in range(chain_count):
            g_var.skip_disul[chain]=False
    return coord_atomistic

CHAIN_CONTACT = 6   # A; beads of two CG chains closer than this are in contact

def periodic_contacts(beads):
#### contacts[a][b] = {(x, y, z): distance}: the box vectors to add to chain b to put it in contact with chain a.
#### beads is a list of coordinate arrays, one for each chain
    owner = np.repeat(np.arange(len(beads)), [len(xyz) for xyz in beads])
    xyz = np.concatenate(beads)
    inverse = np.linalg.inv(g_var.r_b_vec)
    cell = np.floor(xyz.dot(inverse.T)).astype(int)
    wrapped = xyz-cell.dot(g_var.r_b_vec.T)
    margin = CHAIN_CONTACT*np.linalg.norm(inverse, axis=1)      #### the contact distance in fractions of the box
    copies, copy_of, copy_cell = [], [], []
    for image in np.stack(np.meshgrid(*[(-1, 0, 1)]*3), axis=-1).reshape(-1, 3):
        moved = wrapped+image.dot(g_var.r_b_vec.T)
        fraction = moved.dot(inverse.T)
        near = np.flatnonzero(np.all((fraction > -margin) & (fraction < 1+margin), axis=1))
        copies.append(moved[near])
        copy_of.append(near)
        copy_cell.append(image-cell[near])
    copy_of, copy_cell = np.concatenate(copy_of), np.concatenate(copy_cell)
    pairs = cKDTree(wrapped).sparse_distance_matrix(cKDTree(np.concatenate(copies)), CHAIN_CONTACT, output_type='ndarray')
    pairs = pairs[owner[pairs['i']] != owner[copy_of[pairs['j']]]]
    contacts = [{} for _ in beads]
    if len(pairs):
        rows = np.column_stack((owner[pairs['i']], owner[copy_of[pairs['j']]], copy_cell[pairs['j']]+cell[pairs['i']]))
        rows, group = np.unique(rows, axis=0, return_inverse=True)
        distance = np.full(len(rows), np.inf)
        np.minimum.at(distance, group.ravel(), pairs['v'])
        for (a, b, *shift), value in zip(rows.tolist(), distance.tolist()):
            contacts[a].setdefault(b, {})[tuple(shift)] = value
    return contacts

def gather_protein_chains(coord_atomistic):
#### The chains of a complex are separate molecules, so a simulation frame often has them in different periodic images.
#### Put chains that are in contact through a box edge side by side, with the centre of every complex in the box (beads,
#### built atoms and backbone). Chains in contact as they are stay so. Returns the chains moved relative to their complex
    chains = list(coord_atomistic)
    if len(chains) < 2 or g_var.args.box is not None:
        return []
    cg = g_var.cg_residues['PROTEIN']
    beads = [np.array([bead['coord'] for residue in coord_atomistic[chain] for bead in cg[residue].values()], dtype=float)
             for chain in chains]
    contacts = periodic_contacts(beads)
    shift, joined = {}, []
    for first in range(len(chains)):
        if first in shift:
            continue
        shift[first] = np.zeros(3, dtype=int)
        members, waiting = [first], []
        while True:
            for other, images in contacts[members[-1]].items():
                for image, distance in images.items():
                    away = tuple((shift[members[-1]]+image).tolist())
    #### chains that touch as they are come first, then the shortest distance
                    heapq.heappush(waiting, (any(away), distance, other, away))
            while waiting and waiting[0][2] in shift:
                heapq.heappop(waiting)
            if not waiting:
                break
            other, away = heapq.heappop(waiting)[2:]
            shift[other] = np.array(away)
            members.append(other)
        usual = max(map(tuple, (shift[i].tolist() for i in members)), key=[tuple(shift[i].tolist()) for i in members].count)
        joined += [chains[i] for i in sorted(members) if tuple(shift[i].tolist()) != usual]
        centre = np.mean(np.concatenate([beads[i]+shift[i].dot(g_var.r_b_vec.T) for i in members]), axis=0)
        for i in members:
            shift[i] = shift[i]-np.floor(np.linalg.solve(g_var.r_b_vec, centre)).astype(int)
    for i, chain in enumerate(chains):
        if not np.any(shift[i]):
            continue
        vector = np.dot(g_var.r_b_vec, shift[i])
        for residue in coord_atomistic[chain]:
            for site in list(cg[residue].values())+list(coord_atomistic[chain][residue].values()):
                site['coord'] = site['coord']+vector
        g_var.backbone_coords[chain] = [np.append(xyz[:3]+vector, xyz[3:]) for xyz in g_var.backbone_coords[chain]]
    if joined:
        print('Moved chain '+', '.join(map(str, sorted(joined)))+' of the protein by a box length, next to the chains it touches '
              'across the periodic boundary\n')
    return joined

################# Fixes disulphide bond, martini cysteine bone is too far apart to be picked up by pdb2gmx. 
#### 

def input_sulphurs(chain, index):
    """The sulphur of residue `index` of a CG chain in every atomistic input chain that holds it, found by the sequence
    around it (at least 5 residues), as (input chain, coordinate). Input chains keep their own coordinates until
    align_user_chains."""
    found = []
    for raw, residues in g_var.atomistic_protein_input_raw.items():
        matcher = difflib.SequenceMatcher(None, g_var.seq_cg['PROTEIN'][chain], g_var.seq_at['PROTEIN'][raw], autojunk=False)
        for cg_start, at_start, size in matcher.get_matching_blocks():
            if size >= 5 and cg_start <= index < cg_start + size:
                residue = list(residues.values())[at_start + index - cg_start]
                found += [(raw, atom['coord']) for atom in residue.values()
                          if atom['res_type'] == 'CYS' and atom['atom'].upper() == 'SG']
    return found

def disulphide_in_input(chain, res_1, res_2):
    """Whether two cysteines of a CG chain are bonded in the atomistic input (sulphurs within 2.3 A in any copy, as for
    the matched chains); None if there is no input or no copy of the chain holds both."""
    if not g_var.user_at_input or not g_var.atomistic_protein_input_raw:
        return None
    #### the sulphurs of two copies of the chain can be anywhere, also close to each other between two chains. Parts of one
    #### supplied chain are one copy, and so are parts on the same CG chain
    supplied, on_cg = supplied_chain_ids(), g_var.cg_chain_group
    distances = [np.linalg.norm(a - b) for part_1, a in input_sulphurs(chain, int(res_1))
                 for part_2, b in input_sulphurs(chain, int(res_2))
                 if supplied[part_1] == supplied[part_2] or (part_1 in on_cg and on_cg[part_1] == on_cg.get(part_2))]
    return bool(min(distances) <= 2.3) if distances else None

def ask_if_disulphide(chain, res_1, res_2):
    bonded = disulphide_in_input(chain, res_1, res_2)
    if bonded is not None:
        print('Disulphide bond in chain '+str(chain)+' '+str(res_1)+'--'+str(res_2)+': '+('yes' if bonded else 'no')+' (from the atomistic input)')
        return bonded
    while True:
        try:
            answer = str(input('\nAre these residues connected by a disulphide bond in chain '+str(chain)+' (Y/N): '+str(res_1)+'--'+str(res_2)+': '))
            if answer.lower() in ['yes','y']:
                return True
            elif answer.lower() in ['no','n']:
                return False
            else:
                print("Oops! That was an invalid choice.")
        except EOFError:
            raise InputError('Residues '+str(res_1)+' and '+str(res_2)+' of chain '+str(chain)+' may be connected by a disulphide bond, '
                             'and there is no terminal to ask at. Use -silent to connect all such pairs, or -cys to set the distance.')

def find_disulphide_bonds_user_sup():
    for chain in g_var.atomistic_protein_input_aligned:
        g_var.user_cys_bond[chain]=[]
        cysteines = []
        cys_resid = []
        for part in g_var.atomistic_protein_input_aligned[chain]:
            for resid in g_var.atomistic_protein_input_aligned[chain][part]:
                atom = next(iter(g_var.atomistic_protein_input_aligned[chain][part][resid]))
                if g_var.atomistic_protein_input_aligned[chain][part][resid][atom]['res_type'] == 'CYS':
                    for atom in g_var.atomistic_protein_input_aligned[chain][part][resid]:
                        if 'S' in g_var.atomistic_protein_input_aligned[chain][part][resid][atom]['atom'].upper() :
                            cys_resid.append(resid)
                            cysteines.append(g_var.atomistic_protein_input_aligned[chain][part][resid][atom]['coord'])
        if len(cysteines)>=2:
            tree = cKDTree(cysteines)
            done_query=[]
            for cys_index, cys in enumerate(cysteines):
                query = tree.query_ball_point(cys, r=2.3)
                if len(query) == 2 and query not in done_query:
                    g_var.user_cys_bond[chain].append([cys_resid[query[0]],cys_resid[query[1]]])
                    done_query.append(query)

def find_disulphide_bonds_de_novo():
    for chain in g_var.coord_atomistic:
        if not g_var.skip_disul[chain]:
            offset = next(iter(g_var.coord_atomistic[chain]))
            if chain not in g_var.user_cys_bond:
                g_var.user_cys_bond[chain]=[]
            cysteines = []
            cys_resid = []
            for resid in g_var.coord_atomistic[chain]:
                resid_corrected=np.array(resid)-offset
                run = True
                if len(g_var.user_cys_bond) > 0:
                    for bonds in g_var.user_cys_bond[chain]:
                        if resid_corrected in bonds:
                            run=False
                if run:
                    atom = next(iter(g_var.coord_atomistic[chain][resid]))
                    if g_var.coord_atomistic[chain][resid][atom]['res_type'] == 'CYS':
                        for atom in g_var.coord_atomistic[chain][resid]:
                            if 'S' in g_var.coord_atomistic[chain][resid][atom]['atom'].upper():
                                cys_resid.append(resid_corrected)
                                cysteines.append(g_var.coord_atomistic[chain][resid][atom]['coord'])
            #### a bond in the CG model: SC1 beads 2.4 A apart. Taken first, nearest pair first, as a third cysteine
            #### within -cys (7 A by default) hides it from the search below. A CXXC motif has a bond too
            declined = []
            if len(cys_resid)>=2:
                bonded = set()
                for a, b in sorted(cKDTree(cysteines).query_pairs(min(3, g_var.args.cys)), key=lambda pair: np.linalg.norm(cysteines[pair[0]]-cysteines[pair[1]])):
                    if abs(cys_resid[a]-cys_resid[b]) > 2 and not bonded & {a, b}:
                        if g_var.args.silent or ask_if_disulphide(chain, cys_resid[a], cys_resid[b]):
                            g_var.user_cys_bond[chain].append([cys_resid[a], cys_resid[b]])
                            bonded |= {a, b}
                        else:
                            declined.append([cys_resid[a], cys_resid[b]])
                cys_resid = [resid for i, resid in enumerate(cys_resid) if i not in bonded]
                cysteines = [xyz for i, xyz in enumerate(cysteines) if i not in bonded]
            if len(cys_resid)>=2:
                tree = cKDTree(cysteines)
                done_query=[]
                for cys_index, cys in enumerate(cysteines):
                    query = tree.query_ball_point(cys, r=g_var.args.cys)
                    if len(query) == 2 and query not in done_query:
                        if cys_resid[query[1]] - cys_resid[query[0]] > 4 and [cys_resid[query[0]], cys_resid[query[1]]] not in declined:
                            disul = True if g_var.args.silent else ask_if_disulphide(chain, cys_resid[query[0]],cys_resid[query[1]])
                            if disul:
                                g_var.user_cys_bond[chain].append([cys_resid[query[0]],cys_resid[query[1]]])
                        done_query.append(query)

def find_disulphide_bonds_between_chains():
#### Every chain gets its own topology, so a disulphide bond between two chains (insulin, antibodies) cannot be made.
#### Say so, instead of leaving two reduced cysteines side by side without a word. Bonded SC1 beads are 2.4 A apart
    cysteines, chain_resid = [], []
    for chain in g_var.coord_atomistic:
        for number, residue in enumerate(g_var.coord_atomistic[chain]):
            beads = g_var.cg_residues['PROTEIN'][residue]
            if 'SC1' in beads and beads['SC1']['residue_name'] == 'CYS':
                cysteines.append(beads['SC1']['coord'])
                chain_resid.append((chain, number))
    if len(cysteines) < 2:
        return []
    pairs = [(chain_resid[a], chain_resid[b]) for a, b in sorted(cKDTree(cysteines).query_pairs(3))
             if chain_resid[a][0] != chain_resid[b][0]]
    for (chain_1, resid_1), (chain_2, resid_2) in pairs:
        print('WARNING: CYS '+str(resid_1)+' of chain '+str(chain_1)+' and CYS '+str(resid_2)+' of chain '+str(chain_2)+
              ' look disulphide bonded. CG2AT cannot bond two chains: both are built reduced')
    return pairs

def correct_disulphide_bonds(coordinates_atomistic):
    for chain in coordinates_atomistic:
        offset = next(iter(coordinates_atomistic[chain]))
        for bonds in g_var.user_cys_bond[chain]:
            bonds_corrected=np.array(bonds)+offset
            at_num=[]
            at_coord=[]
            for resid in bonds_corrected: 
                for atom in coordinates_atomistic[chain][resid]:
                    if 'S' in coordinates_atomistic[chain][resid][atom]['atom'].upper():
                        at_num.append(atom)
                        at_coord.append(coordinates_atomistic[chain][resid][atom]['coord'])
            new_c1, new_c2 = shrink_coordinates(at_coord[0],at_coord[1])
            coordinates_atomistic[chain][bonds_corrected[0]][at_num[0]]['coord']=new_c1
            coordinates_atomistic[chain][bonds_corrected[1]][at_num[1]]['coord']=new_c2
    return coordinates_atomistic

def shrink_coordinates(c1,c2):
    vector = c1-c2
    scale=0.05
    while True:
        new_c1 = c1 - (vector*scale)
        new_c2 = c2 + (vector*scale)
        dist = gen.calculate_distance(new_c1,new_c2)
        if dist > 2.1:
            scale+=0.0025
        elif dist < 1.9:
            scale-=0.001
        else:
            return new_c1, new_c2

#### disulphide checker end

### writes out final de_novo atomistic coordinates

def finalise_novo_atomistic(coord_atomistic, sys_type):
    final_at_residues={}
    final_at = {}
    pdb_output = None
    cross_vector = None
    for chain in coord_atomistic: 
        at_number=0    
        final_at_residues[chain]={}  
        final_at[chain]={}
        coords=[]
        skip = os.path.exists(g_var.working_dir+sys_type+'/'+sys_type+'_de_novo_'+str(chain)+'.pdb')
        if not skip:
            pdb_output = gen.create_pdb(g_var.working_dir+sys_type+'/'+sys_type+'_de_novo_'+str(chain)+'.pdb')
        for res_index, residue_id in enumerate(coord_atomistic[chain]):
            if coord_atomistic[chain][residue_id][next(iter(coord_atomistic[chain][residue_id]))]['res_type'] in g_var.mod_residues+g_var.o_residues:
                coord_atomistic[chain][residue_id] = at_mod.check_hydrogens(coord_atomistic[chain][residue_id])
            if sys_type == 'PROTEIN' and not explicit_backbone(g_var.cg_residues['PROTEIN'][residue_id]):
                if res_index <= len(coord_atomistic[chain])-3:
                    coord_atomistic[chain][residue_id], cross_vector = fix_carbonyl_chiral(residue_id, g_var.cg_residues['PROTEIN'], coord_atomistic[chain][residue_id], False)
                elif res_index < len(coord_atomistic[chain]) and cross_vector is not None:
                    coord_atomistic[chain][residue_id], cross_vector = fix_carbonyl_chiral(residue_id, g_var.cg_residues['PROTEIN'], coord_atomistic[chain][residue_id], cross_vector)
            order = np.sort(np.array(list(coord_atomistic[chain][residue_id].keys())))
            for at_val, atom in enumerate(order):
                coord_atomistic[chain][residue_id][atom]['resid'] = res_index
                coords.append(coord_atomistic[chain][residue_id][atom]['coord'])
                final_at[chain][at_number]=coord_atomistic[chain][residue_id][atom]
                at_number+=1               
            final_at_residues[chain][res_index]=coord_atomistic[chain][residue_id]
        coords = at_mod.check_atom_overlap(coords)
        for atom in final_at[chain]:
            final_at[chain][atom]['coord']=coords[atom]
            if not skip:
                x, y, z = gen.trunc_coord(final_at[chain][atom]['coord'])
                pdb_output.write(g_var.pdbline%((atom,final_at[chain][atom]['atom'],final_at[chain][atom]['res_type'],' ',\
                                final_at[chain][atom]['resid'],x,y,z,1,0))+'\n')
    if pdb_output is not None:
        pdb_output.close()
    return final_at_residues

########################################### fix carbonyl section 

def get_crossvector(cg, residue_id):
    ca=[]
    res_off = 0
    for x in range(2):
        for bead in cg[residue_id+res_off]:
            resname = cg[residue_id+res_off][next(iter(cg[residue_id+res_off]))]['residue_name']
            if bead in g_var.res_top[resname]['CONNECT']:
                if x == 0 :
                    ca.append(cg[residue_id+res_off][bead]['coord'])
                for con_val, con_dir in enumerate(g_var.res_top[resname]['CONNECT'][bead]['dir']):
                    if con_dir > 0:
                        ca.append(cg[residue_id+con_dir+res_off][g_var.res_top[resname]['CONNECT'][bead]['Con_Bd'][con_val]]['coord'])
                        res_off = con_dir      
    return ca

def explicit_backbone(cg_residue):
#### the high-resolution Martini 3 protein model has a bead for each of N, CA, C and O, so the carbonyl is already
#### in place. The cross-vector rule is for models that lack it: it would turn the O out of the peptide plane
    return {'N', 'CA', 'C', 'O'} <= set(cg_residue)

def get_chiral_carbonyl(at):
    carbonyl = {}
    for atom in at:
        if at[atom]['atom'] in ['N','CA', 'C', 'O']:
            carbonyl[at[atom]['atom']] = atom
    return carbonyl

def correct_carbonyl_alignment(at, cross_vector, carbonyl):
    rotation = at_mod.align_to_vector(at_mod.noramlised_vector(at[carbonyl['O']]['coord'],at[carbonyl['C']]['coord']), cross_vector)
    at[carbonyl['O']]['coord'] = (at[carbonyl['O']]['coord']-at[carbonyl['C']]['coord']).dot(rotation)+at[carbonyl['C']]['coord']
    at[carbonyl['C']]['coord'] = at[carbonyl['C']]['coord'] + cross_vector*0.2
    at[carbonyl['N']]['coord'] = at[carbonyl['N']]['coord'] - cross_vector*0.5
    return at

def fix_carbonyl_chiral(residue_id, cg, at, cross_vector):
    carbonyl = get_chiral_carbonyl(at)
    chiral = at_mod.get_chiral_non_carbonyl(at)
    if not np.any(cross_vector):
        ca = get_crossvector(cg, residue_id)
        cross_vector = at_mod.find_cross_vector( ca )
    at = correct_carbonyl_alignment(at, cross_vector, carbonyl)
#    if len(g_var.res_top[at[1]['res_type']]['CHIRAL']) >= 2:
#        at = at_mod.correct_chiral_atoms(at, chiral)
    return at, cross_vector


### align sequences of user AT structure and CG input

def add_to_sequence(sequence, residue, chain_count):
    if residue in g_var.o_residues:
        if residue in g_var.other:
            sequence[chain_count]+=g_var.other[residue]
        else:
            sequence[chain_count]+=residue
    elif residue in g_var.aas:
        sequence[chain_count]+=g_var.aas[residue]
    else:
        sequence[chain_count]+='X'    
    return sequence

def check_sequence():
    g_var.seq_at['PROTEIN'] = {}
    for chain in range(len(g_var.atomistic_protein_input_raw)):
        g_var.seq_at['PROTEIN'][chain]=[]
        for resid in g_var.atomistic_protein_input_raw[chain]:
            for atom in g_var.atomistic_protein_input_raw[chain][resid]:
                g_var.seq_at['PROTEIN'] = add_to_sequence(g_var.seq_at['PROTEIN'], g_var.atomistic_protein_input_raw[chain][resid][atom]['res_type'], chain)
                break

def find_sequence(part, whole):
    """every index of part in whole as an unbroken run"""
    return [start for start in range(len(whole) - len(part) + 1) if whole[start:start + len(part)] == part]

def divide_chain(chain_at, lengths):
    """residues of an atomistic input chain, divided into runs of the given lengths"""
    residues, start, parts = list(g_var.atomistic_protein_input_raw[chain_at].items()), 0, []
    for length in lengths:
        parts.append(dict(residues[start:start + length]))
        start += length
    return parts

def same_residues_in_order(sys_type):
    """whether the atomistic input holds the residues of the CG protein in the same order, however they are divided"""
    seq_at, seq_cg = g_var.seq_at[sys_type], g_var.seq_cg[sys_type]
    return [r for c in sorted(seq_at) for r in seq_at[c]] == [r for c in sorted(seq_cg) for r in seq_cg[c]]

def divide_input_as_cg(sys_type):
    """Divide the atomistic input wherever the CG protein is divided.

    The input's chains are found by C-N distance and the CG chains by the CG beads, so the two ends at missing residues
    can be one chain in the input and two in the CG. The joined chain is then in no single CG chain and all of it was
    left out. When both hold the same residues in the same order, the input is divided at the CG chain ends too; divisions
    only the input has are kept. Otherwise a chain found in no CG chain is divided where the residue numbers of the
    supplied file jump, if every piece is then found.
    """
    seq_at, seq_cg = g_var.seq_at[sys_type], g_var.seq_cg[sys_type]
    raw = g_var.atomistic_protein_input_raw
    unmatched = [c for c in range(len(raw)) if not any(find_sequence(seq_at[c], cg) for cg in seq_cg.values())]
    same_order = same_residues_in_order(sys_type)
    if not unmatched and not same_order:
        return
    cg_ends = set(np.cumsum([len(seq_cg[c]) for c in range(len(seq_cg))]).tolist())
    divided, start = [], 0
    for chain_at in range(len(raw)):
        length = len(seq_at[chain_at])
        cuts = []
        if same_order:
            cuts = [i for i in range(1, length) if start + i in cg_ends]
        elif chain_at in unmatched:
            numbers = [next(iter(residue.values())).get('number', number) for number, residue in raw[chain_at].items()]
            jumps = [i for i in range(1, length) if numbers[i] != numbers[i-1] + 1]
            edges = [0] + jumps + [length]
            if all(any(find_sequence(seq_at[chain_at][a:b], cg) for cg in seq_cg.values()) for a, b in zip(edges, edges[1:])):
                cuts = jumps
        edges = [0] + cuts + [length]
        divided += divide_chain(chain_at, [b - a for a, b in zip(edges, edges[1:])])
        if cuts:
            print('Atomistic input chain '+str(chain_at)+' divided into '+str(len(cuts)+1)+
                  (' as in the CG protein' if same_order else ' at missing residues'))
        start += length
    if len(divided) != len(raw):
        g_var.atomistic_protein_input_raw = dict(enumerate(divided))
        g_var.chain_count = len(divided)
        check_sequence()

def supplied_chain_ids():
    """The chain that every part of the atomistic input belongs to: its letter and a number. A residue number that comes
    again with the same letter, or without letters (a .gro file), is of another chain."""
    ids, numbers, count = [], {}, {}
    for _, part in sorted(g_var.atomistic_protein_input_raw.items()):
        atoms = [next(iter(residue.values())) for residue in part.values()]
        letter = str(atoms[0].get('chain') or '').strip()
        found = {atom.get('number', number) for number, atom in zip(part, atoms)}
        if numbers.setdefault(letter, set()) & found:
            count[letter], numbers[letter] = count.get(letter, 0)+1, set()
        numbers[letter] |= found
        ids.append((letter, count.get(letter, 0)))
    return ids

def align_chain_sequence(sys_type):
#### Place every chain of the supplied structure, or part of a chain if it has gaps, on a CG chain with that sequence:
#### first by sequence and order, then by position where several CG chains have the sequence
    divide_input_as_cg(sys_type)
    raw = g_var.atomistic_protein_input_raw
    seq_at, seq_cg = g_var.seq_at[sys_type], g_var.seq_cg[sys_type]
    fits = {part: [(chain, start) for chain in seq_cg for start in find_sequence(seq_at[part], seq_cg[chain])] for part in sorted(raw)}
    sort_chains(sys_type)
    placed = place_by_order(fits, sys_type)
    if any(places and part not in placed for part, places in fits.items()):
        #### more copies than the CG has, and residues can be missing in each: the most complete copies first
        ids = supplied_chain_ids()
        held = {chain_id: sum(len(seq_at[part]) for part in fits if fits[part] and ids[part] == chain_id) for chain_id in ids}
        complete = place_by_order(fits, sys_type, sorted(fits, key=lambda part: (-held[ids[part]], ids.index(ids[part]), part)))
        if sum(len(seq_at[part]) for part in complete) > sum(len(seq_at[part]) for part in placed):
            placed = complete
    placed = place_by_position(placed, fits, sys_type)
    for part in fits:
        if part not in placed:
            print('\nCannot find a match for user supplied chain: '+str(part)+(', another copy is used' if fits[part] else ''))
            continue
        chain, start = placed[part]
        residues = {start+position: residue for position, residue in enumerate(raw[part].values())}
        g_var.atomistic_protein_input_aligned.setdefault(chain, {})[str(start)+':'+str(start+len(residues))] = residues
        g_var.cg_chain_group[part] = chain
    if not placed:
        print('WARNING: the supplied structure is not used. None of its chains has the sequence of a CG chain, or of a part of one')
    check_chain_alignment_coverage(sys_type)

    if len(raw) < len(seq_cg):
        print('### WARNING you have supplied fewer chains than exist in the CG system ###\n')
    g_var.user_at_input = len(placed) > 0
    if g_var.args.v >= 2:
        print(gen.print_sequnce_info('PROTEIN'))

def overlapping(placed, place, length):
    """the parts that are placed on any of these residues: length residues from place, a CG chain and a position in it"""
    chain, start = place
    seq_at = g_var.seq_at['PROTEIN']
    return [part for part, (other, first) in placed.items() if other == chain and first < start+length and start < first+len(seq_at[part])]

def place_by_order(fits, sys_type, order=None):
    """{part of the atomistic input: (CG chain, position)}, every part on residues of its own, the parts taken in the given
    order (default: as supplied). By preference
       - the same residue of the CG, if the atomistic input and the CG hold the same residues in the same order
       - the CG chain that holds the part before it, if both are of the same chain, and there behind that part
       - a CG chain that it covers from end to end, if it is a whole chain
       - the first CG chain that it fits in, but not one that a whole chain still to come needs,
         nor before or between parts that are placed already
    """
    seq_at, seq_cg = g_var.seq_at[sys_type], g_var.seq_cg[sys_type]
    ids = supplied_chain_ids()
    whole = [ids.count(chain_id) == 1 for chain_id in ids]
    own = {}
    if same_residues_in_order(sys_type):
        residues = [(chain, position) for chain in sorted(seq_cg) for position in range(len(seq_cg[chain]))]
        own = {part: residues[sum(len(seq_at[other]) for other in range(part))] for part in fits}
    placed, last, ends, order = {}, {}, {}, list(fits) if order is None else order
    for number, part in enumerate(order):
        length = len(seq_at[part])
        to_come = [seq_at[other] for other in order[number+1:] if whole[other]]
        def preference(place):
            chain, start = place
            if place == own.get(part):
                return 0
            if start < ends.get(chain, 0):
                return 5
            if chain == last.get(ids[part]):
                return 1
            if chain not in ends and whole[part] and seq_cg[chain] == seq_at[part]:
                return 2
            needed = chain not in ends and to_come.count(seq_cg[chain]) >= sum(
                other not in ends and seq_cg[other] == seq_cg[chain] for other in seq_cg)
            return 4 if needed else 3
        free = [place for place in fits[part] if not overlapping(placed, place, length)]
        if free:
            chain, start = placed[part] = min(free, key=lambda place: (preference(place), place))
            last[ids[part]], ends[chain] = chain, max(start+length, ends.get(chain, 0))
    return make_room(placed, fits, order)

def make_room(placed, fits, order):
    """Places for the parts that have none, where others can move to free one."""
    seq_at = g_var.seq_at['PROTEIN']
    def move(part, moving):
        blocked = [(overlapping(placed, place, len(seq_at[part])), place) for place in fits[part] if (part, place) not in tried]
        for others, place in sorted(blocked, key=lambda item: len(item[0])):
            if (part, place) in tried or moving & set(others):
                continue
            tried.add((part, place))
            before = dict(placed)
            for other in others:
                del placed[other]
            placed[part] = place
            if all(move(other, moving | set(others)) for other in others):
                return True
            placed.clear()
            placed.update(before)
        return False
    tried = set()                #### without success for one part, these are of no use for the next one either
    for part in order:
        if part not in placed and move(part, {part}):
            tried.clear()
    return placed

def place_by_position(placed, fits, sys_type):
    """The places of place_by_order, corrected with the positions of the parts in the atomistic input, which has to fit on
    the CG as rigid bodies: the parts of a CG chain together, and the CG chains of a group (-group). Any copy of a chain has
    the right sequence, but with parts of two copies on one CG chain, or the copies in another order, they do not fit.
    The best places have the lowest cost, in squared A summed over the residues: the squared distance to the CG,
    LEFT_OUT for a residue without a place, and MIXED for one on a CG chain with more of another copy."""
    LEFT_OUT, MIXED = 20**2, 14**2
    seq_at, seq_cg, groups, ids = g_var.seq_at[sys_type], g_var.seq_cg[sys_type], g_var.group_chains, supplied_chain_ids()
    cg = {chain: np.array([xyz[:3] for xyz in g_var.backbone_coords.get(chain, [])]) for chain in seq_cg}
    if not placed or any(len(cg[chain]) != len(seq_cg[chain]) for chain in seq_cg):
        return placed
    #### for every part and place the sums that the best fit is found from: of the supplied backbone (a) and its CG beads (c)
    rows, sums = {}, []
    for part, places in fits.items():
        backbone = [np.array([[*atom['coord'], atom['frag_mass']] for atom in residue.values() if atom['frag_mass'] > 0])
                    for residue in g_var.atomistic_protein_input_raw[part].values()]
        held = [number for number, atoms in enumerate(backbone) if len(atoms)]
        if not held:
            return placed
        a = np.array([np.average(backbone[number][:,:3], axis=0, weights=backbone[number][:,3]) for number in held])
        for chain, start in places:
            c = cg[chain][np.array(held)+start]
            rows[part, (chain, start)] = len(sums)
            sums.append(np.concatenate([[len(a)], a.sum(axis=0), c.sum(axis=0), a.T.dot(c).ravel(), [np.sum(a**2)+np.sum(c**2)]]))
    sums, items = np.array(sums), list(rows)
    length = {part: len(seq_at[part]) for part, places in fits.items() if places}
    def best_fit(total):
        """rotation, translation and the squared distances that are left, summed"""
        a, c = total[1:4]/total[0], total[4:7]/total[0]
        u, sizes, vt = np.linalg.svd(total[7:16].reshape(3, 3)-total[0]*np.outer(a, c))
        turned = np.array([1, 1, np.sign(np.linalg.det(u.dot(vt)))])
        rotation = (u*turned).dot(vt)
        return rotation, c-a.dot(rotation), max(0, total[16]-total[0]*(a.dot(a)+c.dot(c))-2*np.sum(sizes*turned))
    def misfit(places, body_of, bodies):
        left = 0
        for body in bodies:
            held = [rows[item] for item in places.items() if body_of[item[1][0]] == body]
            left += best_fit(sums[held].sum(axis=0))[2] if held else 0
        return left
    def mixed(places):
        """parts on a CG chain with more residues of another copy, while their own copy has parts elsewhere too"""
        on_chain, found = {}, []
        for part, (chain, _) in places.items():
            on_chain.setdefault(chain, {}).setdefault(ids[part], []).append(part)
        for copies in on_chain.values():
            if len(copies) > 1:
                most = max(copies, key=lambda copy: sum(length[part] for part in copies[copy]))
                found += [part for copy, parts in copies.items() if copy != most for part in parts
                          if any(ids[other] == copy and other not in parts for other in length)]
        return found
    def cost(places, body_of, bodies):
        return (misfit(places, body_of, bodies) + MIXED*sum(length[part] for part in mixed(places))
                + LEFT_OUT*sum(length[part] for part in length if part not in places))
    def exchange(places, body_of, closer):
        """let two parts change places, or one move to a free place, if that brings them this much closer to the CG (A)"""
        def better(part):
            chain, start = places[part]
            for place in fits[part]:
                others = [other for other in overlapping(places, place, len(seq_at[part])) if other != part]
                if place == places[part] or len(others) > 1:
                    continue
                trial = {number: old for number, old in places.items() if number not in others}
                trial[part] = place
                for other in others:
                    back = [old for old in fits[other] if old[0] == chain and not overlapping(trial, old, len(seq_at[other]))]
                    if back:
                        trial[other] = min(back, key=lambda old: abs(old[1]-start))
                bodies = {body_of[chain], body_of[place[0]]}
                if len(trial) == len(places) and (cost(places, body_of, bodies)-cost(trial, body_of, bodies)
                                                  > closer**2*sum(length[moved] for moved in [part]+others)):
                    return trial
            return None
        for _ in range(10):
            before = places
            for part in sorted(places):
                body = body_of[places[part][0]]
                alone = sum(body_of[chain] == body for chain, _ in places.values()) == 1
                if len(fits[part]) > 1 and not alone and cost(places, body_of, [body]) > closer**2*length[part]:
                    places = better(part) or places
            if places == before:
                break
        return places

    def leave_out(places, body_of):
        """without the parts of another copy on a CG chain that are far from their place there"""
        for part in mixed(places):
            without = {other: place for other, place in places.items() if other != part}
            body = [body_of[places[part][0]]]
            if cost(without, body_of, body) < cost(places, body_of, body):
                places = without
        return places

    def place_by_shape(places, closer, share):
        """Copies of a chain can have different shapes, each bent as its place needs. Then the shape shows which CG chain a
        copy belongs on, also if every CG chain is fitted on its own. Finds the best of all orders, with the parts that are
        on one CG chain moved together, and with the copies that have no place yet. An exchange of two or more copies is
        made if it brings them this much closer to the CG (A), and their squared distances to less than this share."""
        held = {}
        for part, (chain, start) in places.items():
            held.setdefault(chain, []).append((part, start))
        now, copies = list(held), list(held.values())       #### the CG chain of every copy (None: no place yet), and its parts
        for part in fits:
            if fits[part] and part not in places and ids.count(ids[part]) == 1:
                now.append(None)
                copies.append([(part, 0)])
        size = [sum(length[part] for part, _ in copy) for copy in copies]
        def off(copy, chain, moved=0):
            on = [rows.get((part, (chain, start+moved))) for part, start in copy]
            return best_fit(sums[on].sum(axis=0))[2] if None not in on else np.inf
        if all(chain is None or off(copy, chain) <= closer**2*residues for copy, chain, residues in zip(copies, now, size)):
            return places
        chains, where = list(seq_cg), {}
        #### a row for every copy, and one for every CG chain that stays empty; a column for every CG chain, and one for
        #### every copy that is not used. A copy only moves if that is worth it
        away = np.full((len(copies), len(chains)), np.inf)
        for row, copy in enumerate(copies):
            for column, chain in enumerate(chains):
                starts = [start for other, start in fits[copy[0][0]] if other == chain] if now[row] is None else [0]
                if starts:
                    where[row, chain] = min(starts, key=lambda start: off(copy, chain, start))
                    away[row, column] = off(copy, chain, where[row, chain])
        lengths = np.array([len(seq_cg[chain]) for chain in chains])
        table = np.zeros((len(copies)+len(chains), len(chains)+len(copies)))
        table[:len(copies), :len(chains)] = away + LEFT_OUT*(lengths-np.array(size)[:,None])
        table[:len(copies), :len(chains)] += [[residues*(chain != old) for chain in chains] for residues, old in zip(size, now)]
        table[len(copies):, :len(chains)] = LEFT_OUT*lengths
        table[np.isinf(table)] = 1e12
        best = [chains[column] if column < len(chains) else None for column in linear_sum_assignment(table)[1][:len(copies)]]
        #### the copies that change places with each other, one exchange after another
        for first in [row for row in range(len(copies)) if best[row] != now[row]]:
            group, reached = {first}, {now[first], best[first]} - {None}
            while True:
                more = {row for row in range(len(copies)) if {now[row], best[row]} & reached} - group
                if not more:
                    break
                group |= more
                reached |= {chain for row in more for chain in (now[row], best[row])} - {None}
            if first != min(row for row in group if best[row] != now[row]):
                continue
            def total(order):
                used = [row for row in group if order[row] is not None]
                return sum(away[row, chains.index(order[row])] for row in used), sum(size[row] for row in used)
            (before, covered), (after, residues) = total(now), total(best)
            if residues < covered or before-after <= closer**2*residues or after >= share*before:
                continue
            moves = {part: (best[row], start+where[row, best[row]]) for row in group if best[row] is not None for part, start in copies[row]}
            dropped = [part for row in group if best[row] is None for part, _ in copies[row]]
            changed = [part for part in sorted(moves) if places.get(part) != moves[part]]
            places = {**{part: place for part, place in places.items() if part not in dropped}, **moves}
            print('Identical chains of the supplied structure have different shapes, and they are in another order than in the CG '
                  'system. Put on the CG chain with their shape: supplied chain '+', '.join('{} on CG chain {}'.format(part, moves[part][0])
                  for part in changed)+' (RMSD {:.1f} -> {:.1f} A)'.format(np.sqrt(before/covered), np.sqrt(after/residues)))
        return places

    #### 1. Parts on a CG chain that do not belong together, and without -group the copies of a chain by their shape
    chains = {chain: chain for chain in seq_cg}
    placed = leave_out(exchange(placed, chains, 3), chains)
    if len(set(groups.values())) == len(groups):
        placed = place_by_shape(placed, 3, 0.7)

    #### 2. Several CG chains as one body: put the supplied chains on the CG chains one by one, and look how much of the
    #### rest is then within 20 A of a place. Of the best of these, keep the one with the lowest cost
    if len(set(groups.values())) == len(groups):
        return placed
    bodies = set(groups.values())
    def deviation(places):
        return np.sqrt(misfit(places, groups, bodies)/sum(length[part] for part in places))
    def nearest(total, within=np.inf):
        """every part on its nearest place, and how far it is from there (squared), with the best fit for these sums"""
        rotation, moved, _ = best_fit(total)
        n, a, c = sums[:,0], sums[:,1:4].dot(rotation), sums[:,4:7]
        away = (sums[:,16]-2*sums[:,7:16].dot(rotation.ravel())+2*(a-c).dot(moved))/n+moved.dot(moved)
        near = np.nonzero(away < within)[0]
        places, taken, off = {}, {chain: [] for chain in seq_cg}, {}
        for row in near[np.argsort(away[near], kind='stable')]:
            part, (chain, start) = items[row]
            end = start+length[part]
            if part not in places and all(end <= first or last <= start for first, last in taken[chain]):
                places[part], off[part] = (chain, start), away[row]
                taken[chain].append((start, end))
        return places, off
    given, lowest, trials = placed, cost(placed, groups, bodies), []
    copies = sorted(set(ids[part] for part in length), key=lambda copy: -sum(length[part] for part in length if ids[part] == copy))
    #### any one chain shows where the rest of a complex goes, so in a large one (a capsid) it is enough to try a few
    for copy in copies[:max(12, len(copies)-len(seq_cg)+1)]:
        for chain in seq_cg:
            source = {}
            for part in length:
                if ids[part] == copy:
                    free = [place for place in fits[part] if place[0] == chain and not overlapping(source, place, len(seq_at[part]))]
                    source.update({part: free[0]} if free else {})
            if source:
                total = sums[[rows[item] for item in source.items()]].sum(axis=0)
                off = nearest(total, LEFT_OUT)[1]
                trials.append((sum(length[part]*(off[part]-LEFT_OUT) for part in off), len(trials), total))
    for _, _, total in sorted(trials)[:10]:
        if deviation(placed) < 2 and len(placed) == len(length):          #### A; no other order is better than that
            break
        trial = leave_out(make_room(nearest(total)[0], fits, list(fits)), groups)
        if cost(trial, groups, bodies) < lowest-sum(length[part] for part in trial):
            placed, lowest = trial, cost(trial, groups, bodies)
    if deviation(placed) >= 2:   #### the groups can be arranged differently, so that no one chain shows where all go
        placed = exchange(placed, groups, 1)
    if placed != given:
        print('Identical chains of the supplied structure are in another order than in the CG system. Reordered them for '
              '-group: RMSD to the CG {:.1f} -> {:.1f} A'.format(deviation(given), deviation(placed)))
    if deviation(placed) > 10:
        print('WARNING: the supplied structure does not fit the CG system as grouped (RMSD {:.0f} A). '.format(deviation(placed))+
              'Supply the chains of one complex, or leave out -group to fit every chain on its own')
    return placed

def sort_chains(sys_type):
    """The rigid-body group of each CG chain, from -group: a chain each by default and for 'chain', one for 'all', or as
    given ({chain: group}, from fetch_chain_groups). A chain left out of the given groups has its own."""
    chains = range(len(g_var.seq_cg[sys_type]))
    if g_var.group_chains is None or (isinstance(g_var.group_chains, str) and g_var.group_chains == 'chain'):
        g_var.group_chains = {i: i for i in chains}
    elif isinstance(g_var.group_chains, str) and g_var.group_chains == 'all':
        g_var.group_chains = {i: 0 for i in chains}
    elif isinstance(g_var.group_chains, dict):
        unknown = sorted(set(g_var.group_chains) - set(chains))
        if unknown:
            raise InputError('-group names chains the CG protein does not have: '+', '.join(map(str, unknown))+' (it has 0 to '+str(len(chains)-1)+')')
        given = g_var.group_chains
        spare = max(given.values(), default=-1) + 1       #### not a chain's own number, which can be a group's
        g_var.group_chains = {i: given.get(i, spare + i) for i in chains}
    else:
        raise CG2ATError('Failed to parse chain sorting')

def check_chain_alignment_coverage(sys_type):
    for key, chain in g_var.atomistic_protein_input_aligned.items():
        total = 0
        for fragment in chain:
            resid_range = fragment.split(':')
            total+=(int(resid_range[1])-int(resid_range[0]))
        if total == len(g_var.seq_cg[sys_type][key]):
            g_var.skip_disul[key]=True
        else:
            g_var.skip_disul[key]=False

#####   aligning user protein chains

def align_user_chains(final_coordinates_atomistic):
    atomistic_protein_centered, cg_com = center_atomistic() ## centers each chain by center of mass
    at_com_group, cg_com_group = rotate_protein_monomers(atomistic_protein_centered, final_coordinates_atomistic, cg_com) 
    atomistic_protein_rotated = apply_rotations_to_chains(final_coordinates_atomistic, atomistic_protein_centered, 
                                                                at_com_group,cg_com_group,cg_com) ## apply rotation matrix to atoms and build in missing residues
    final_user_supplied_coord = correct_disulphide_bonds(atomistic_protein_rotated) ## fixes sulphur distances in user structure
    for chain, protein in final_user_supplied_coord.items():
        at_id=0
        coord=[]
        final_atom = []
        for resid, residue in protein.items():
            for atom in residue.values():
                coord.append(atom['coord'])
                final_atom.append({'atom_name':atom['atom'], 'residue_name':atom['res_type'], 'chain':chain, 'residue_id':resid,\
                                    'x':atom['coord'][0],'y':atom['coord'][1],'z':atom['coord'][2]})
                at_id+=1
        corrected_coords, index_conversion = at_mod.index_conversion_generate(final_atom, coord)
        at_mod.write_pdb(final_atom, corrected_coords, index_conversion, g_var.working_dir+'PROTEIN/PROTEIN_aligned_'+str(chain)+'.pdb')

def center_atomistic():
    cg_com={}
    protein_mass = None
    cg_backbone_masses = None
#### for each protein chain center on cg representation 
    for chain in g_var.atomistic_protein_input_aligned:
        cg_com[chain]=[]
        for part_val, part in enumerate(g_var.atomistic_protein_input_aligned[chain]):
            sls, sle= int(part.split(':')[0]),int(part.split(':')[1])
            if protein_mass is None:
                protein_mass={}
            if chain in g_var.group_chains:
                if g_var.group_chains[chain] not in protein_mass:
                    protein_mass[g_var.group_chains[chain]]=fetch_backbone_mass(g_var.atomistic_protein_input_aligned[chain][part], [])
                else:
                    protein_mass[g_var.group_chains[chain]]=fetch_backbone_mass(g_var.atomistic_protein_input_aligned[chain][part], protein_mass[g_var.group_chains[chain]])
                if cg_backbone_masses is None:
                    cg_backbone_masses = {}
                if g_var.group_chains[chain] not in cg_backbone_masses:
                    cg_backbone_masses[g_var.group_chains[chain]]= g_var.backbone_coords[chain][sls:sle]
                else:
                    cg_backbone_masses[g_var.group_chains[chain]] += g_var.backbone_coords[chain][sls:sle]                  
    g_var.atomistic_protein_input_aligned, cg_com = center_at_protein_chain_groups(g_var.atomistic_protein_input_aligned, cg_com, protein_mass, cg_backbone_masses)
    return g_var.atomistic_protein_input_aligned, cg_com

def center_at_protein_chain_groups(atomistic_protein_input, cg_com, protein_mass, cg_backbone_masses):
    for chain in atomistic_protein_input:
        for part_val, part in enumerate(atomistic_protein_input[chain]):
            sls, sle= int(part.split(':')[0]),int(part.split(':')[1])
            if chain in g_var.group_chains:
                atomistic_protein_mass = at_mod.COM(protein_mass[g_var.group_chains[chain]], 'AT protein chain: '+str(chain))
                cg_com[chain].append(at_mod.COM(cg_backbone_masses[g_var.group_chains[chain]], 'CG protein chain: '+str(chain)))
            else:
                protein_mass=fetch_backbone_mass(atomistic_protein_input[chain][part], [])
                atomistic_protein_mass = at_mod.COM(protein_mass, 'protein at: '+str(chain)+' '+part)#### add center of mass of CG_proteins
                cg_com[chain].append(at_mod.COM(g_var.backbone_coords[chain][sls:sle], 'protein cg: '+str(chain)+' '+part))
            atomistic_protein_input[chain][part] = update_part_coordinate(atomistic_protein_input[chain][part], atomistic_protein_mass, cg_com[chain][part_val])
    return atomistic_protein_input, cg_com

def update_part_coordinate(part, at_com, cg_com):
    #### each atoms coord is updated so the AT COM is the same as the CG
    for residue in part:
        for atom in part[residue]:  
            part[residue][atom]['coord']=part[residue][atom]['coord']-(at_com-cg_com)
    return part

def fetch_backbone_mass(part, protein_mass):
    for residue in part:
    #### creates a list of all coordinates and masses [[coord, mass],[coord, mass]]
        for atom in part[residue]:
            if part[residue][atom]['atom'] in g_var.res_top[part[residue][atom]['res_type']]['ATOMS']:
                protein_mass.append([part[residue][atom]['coord'][0],part[residue][atom]['coord'][1],part[residue][atom]['coord'][2],part[residue][atom]['frag_mass']])    
    return protein_mass

def rotate_protein_monomers(atomistic_protein_centered, final_coordinates_atomistic, cg_com):
#### run through each chain in proteins
    at_com_group, cg_com_group={},{}
    for chain in range(len(final_coordinates_atomistic)):
    #### creates atomistic pdb
        if chain in atomistic_protein_centered:
            for part_val, part in enumerate(atomistic_protein_centered[chain]):
                sls, sle= int(part.split(':')[0]),int(part.split(':')[1])        
                at_centers=[]
            #### runs through every residue and atom  
                for residue in atomistic_protein_centered[chain][part]:
                #### gets center of mass of each residue (note only backbone heavy atoms have a mass)
                    at_centers_iter=[]

                    for atom in atomistic_protein_centered[chain][part][residue]:

                        if atomistic_protein_centered[chain][part][residue][atom]['atom'] in g_var.res_top[atomistic_protein_centered[chain][part][residue][atom]['res_type']]['ATOMS']:
                            at_centers_iter.append(np.append(atomistic_protein_centered[chain][part][residue][atom]['coord'],atomistic_protein_centered[chain][part][residue][atom]['frag_mass']))
                    try:
                        at_centers.append(np.average(np.array(at_centers_iter)[:,:3], axis=0, weights=np.array(at_centers_iter)[:,3]))
                    except BaseException:
                        for atom in atomistic_protein_centered[chain][part][residue]:
                            print(atomistic_protein_centered[chain][part][residue][atom])
                        raise CG2ATError('Atomistic/CG chain mismatch — see above')
                if len(at_centers) == len(np.array(g_var.backbone_coords[chain])[sls:sle,:3]):
                    at_com_group, cg_com_group = return_grouped_rotations(chain, part_val, at_centers, cg_com, at_com_group, cg_com_group, sls, sle)
                else:
                    raise InputError('In chain '+str(chain)+' the atomistic input does not match the CG. CG residues: '+str(len(g_var.backbone_coords[chain]))+', AT residues: '+str(len(at_centers)))
    return at_com_group, cg_com_group

def apply_rotations_to_chains(final_coordinates_atomistic, atomistic_protein_centered, at_com_group,cg_com_group,cg_com):
    final_user_supplied_coord={}
    for chain in range(len(final_coordinates_atomistic)):
        rotations=[]
        if chain in atomistic_protein_centered:
            if chain in g_var.group_chains:
                #### every chain of a group holds the group's centre of mass (center_at_protein_chain_groups)
                group = g_var.group_chains[chain]
                rotate_chain=at_mod.kabsch_rotate(at_com_group[group]-cg_com[chain][0], cg_com_group[group]-cg_com[chain][0])
                rotations = [rotate_chain for part in atomistic_protein_centered[chain]]
            else:
                rotations = at_com_group[chain]
            final_user_supplied_coord[chain] = hybridise_protein_inputs(final_coordinates_atomistic[chain], atomistic_protein_centered[chain], cg_com[chain], rotations, chain)
        else:
            final_user_supplied_coord[chain] = hybridise_protein_inputs(final_coordinates_atomistic[chain], [], [], [], chain)
    return final_user_supplied_coord

def return_indivdual_rotations(chain, part_val, at_centers, cg_com, at_com_group, cg_com_group, sls, sle):
    if chain not in at_com_group:
        at_com_group[chain]=[]
    if len(at_centers) == len(np.array(g_var.backbone_coords[chain])[sls:sle,:3]):
        at_com_group[chain].append(at_mod.kabsch_rotate(np.array(at_centers)-cg_com[chain][part_val], 
                             np.array(g_var.backbone_coords[chain])[sls:sle,:3]-cg_com[chain][part_val]))
    else:
        raise InputError('In chain '+str(chain)+' the atomistic input does not match the CG. CG residues: '+str(len(g_var.backbone_coords[chain]))+', AT residues: '+str(len(at_centers)))    
    return at_com_group

def return_grouped_rotations(chain, part_val, at_centers, cg_com, at_com_group, cg_com_group, sls, sle):
    if chain in g_var.group_chains:
        if g_var.group_chains[chain] not in at_com_group:
            at_com_group[g_var.group_chains[chain]]=[]   
            at_com_group[g_var.group_chains[chain]]=np.array(at_centers)
            cg_com_group[g_var.group_chains[chain]]=np.array(g_var.backbone_coords[chain])[sls:sle,:3]  
        else:
            at_com_group[g_var.group_chains[chain]]=np.append(at_com_group[g_var.group_chains[chain]], np.array(at_centers), axis=0)
            cg_com_group[g_var.group_chains[chain]]=np.append(cg_com_group[g_var.group_chains[chain]], np.array(g_var.backbone_coords[chain])[sls:sle,:3], axis=0)                                                                               
    else:
        at_com_group = return_indivdual_rotations(chain, part_val, at_centers, cg_com, at_com_group, cg_com_group, sls, sle)
    return at_com_group, cg_com_group

def hybridise_protein_inputs(final_coordinates_atomistic, atomistic_protein_centered, cg_com, xyz_rot_apply, chain):
    complete_user_at = {}
    for residue in final_coordinates_atomistic:
        exists=False
        resname = final_coordinates_atomistic[residue][next(iter(final_coordinates_atomistic[residue]))]['res_type']
        if resname in g_var.mod_residues:
            complete_user_at[residue]=final_coordinates_atomistic[residue]
        elif resname not in g_var.mod_residues:
            for part_val, part in enumerate(atomistic_protein_centered):
                if residue in atomistic_protein_centered[part]:
                    exists=True
                    for atom in atomistic_protein_centered[part][residue]:   
                        if atomistic_protein_centered[part][residue][atom]['res_type'] != resname:
                            print('de_novo' , resname,'at_user', atomistic_protein_centered[part][residue][atom]['res_type'])
                            raise CG2ATError('de novo and user-supplied atomistic structures do not match')
                        atomistic_protein_centered[part][residue][atom]['coord'] = at_mod.rotate_atom(atomistic_protein_centered[part][residue][atom]['coord'], cg_com[part_val], xyz_rot_apply[part_val])
                    complete_user_at[residue]=atomistic_protein_centered[part][residue]
        if not exists:
            complete_user_at[residue]=final_coordinates_atomistic[residue]
    return complete_user_at

################################################################## Merge chains ####################    

def correct_amide_h(lines, coords):
    C = N = O = HN = None
    for at_val, atom in enumerate(lines):
        if atom['atom_name'] == 'C':
            C = np.array(coords[at_val])
        if atom['atom_name'] == 'O':
            O = np.array(coords[at_val])
        resname = gen.check_alternate_resname(atom['residue_name'])
        if atom['atom_name'] == g_var.res_top[resname]['amide_h'] and atom['residue_id'] != 0:
            HN = np.array(coords[at_val])
            HN_index = at_val
        if atom['atom_name'] == 'N' and atom['residue_id'] != 0:
            N = np.array(coords[at_val])
        if C is not None and N is not None and O is not None and HN is not None:
            O_C = O - C
            coords[at_val] = N - O_C
            C = N = O = HN = None
    return coords

def create_disres(coord, chain, file, at_start, count):
    P_R = np.array([])
    if chain in g_var.atomistic_protein_input_aligned:
        for key in g_var.atomistic_protein_input_aligned[chain].keys():
            P_R = np.append(P_R, np.arange(int(key.split(':')[0]), int(key.split(':')[1])+1))
        HN, O = get_backbone(coord)
        count, disres = find_connect(coord, P_R, HN, O, at_start, count)
        write_disres(disres)
    return len(coord)+at_start, count

def write_disres(disres):        
    header = True if not os.path.exists(g_var.working_dir+'PROTEIN/PROTEIN_disres.itp') else False
    with open(g_var.working_dir+'PROTEIN/PROTEIN_disres.itp', 'a') as disres_out:
        if header:
            disres_out.write(';backbone hydrogen bonding distance restraints\n\n')
            disres_out.write('[ intermolecular_interactions ]\n[ distance_restraints ]\n')
            disres_out.write(';   i     j type label      funct         lo        up1        up2     weight\n')
        for restraint in disres:
            disres_out.write(restraint)

def get_backbone(coord):
    HN, O = [],[]
    for atom in coord:
        if atom['residue_name'] in g_var.p_residues and atom['atom_name'] == g_var.res_top[atom['residue_name']]['amide_h']:
            HN.append([int(atom['atom_number']), atom['x'], atom['y'], atom['z']])
        if atom['residue_name'] in g_var.p_residues and atom['atom_name'] == 'O':
            O.append([int(atom['atom_number']), atom['x'], atom['y'], atom['z']])
    return np.array(HN), np.array(O)     
            
def find_connect(coord, P_R, HN, O, at_start, count):
    disres = []
    tree = cKDTree(HN[:,1:])
    for carbonyl in O:
        ndx = tree.query_ball_point(carbonyl[1:], r=3)
        if len(ndx) > 0:
            for at in ndx:
                HN_resid = coord[int(HN[at][0])-1]['residue_id']
                O_resid = coord[int(carbonyl[0])-1]['residue_id']
                if HN_resid in P_R and O_resid in P_R and HN_resid not in [O_resid-1 ,O_resid, O_resid+1]:
                    count+=1
                    xyz1 = [coord[int(carbonyl[0])-1]['x'], coord[int(carbonyl[0])-1]['y'], coord[int(carbonyl[0])-1]['z']]
                    xyz2 = [coord[int(HN[at][0])-1]['x'], coord[int(HN[at][0])-1]['y'], coord[int(HN[at][0])-1]['z']]
                    dist = (gen.calculate_distance(xyz1, xyz2)/10)-0.05
                    disres.append('{0:10}{1:10}{2:3}{3:12}{4:12}{5:^12}{6:14}{7:14}{8:5}\n'.format(str(at_start+int(HN[at][0])), str(at_start+int(carbonyl[0])), 
                                                                                                         '1', str(count),'2', '0', str(np.round(dist,4)), str(np.round(dist+0.01,4)), '1'))
    return count, disres 

########################################################### Final structures

def nearest_image(coord, target):
#### shift by whole box vectors that brings the centre of coord nearest to the centre of target
    away = np.mean(target, axis=0)-np.mean(coord, axis=0)
    return np.dot(g_var.r_b_vec, np.round(np.linalg.solve(g_var.r_b_vec, away)))

def label_protein_chains(final_pdb):
#### GROMACS writes a PDB without chain IDs, with every chain in its own periodic image. Give the protein chains of a
#### final structure the letters A, B, C, ..., end each with TER and put it in the periodic image of its CG chain
    names = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    lengths = cg_chain_lengths()
    if len(lengths) < 2:
        return
    with open(final_pdb) as pdb_input:
        lines = pdb_input.readlines()
    rows, last = [[] for _ in lengths], None
    chain, residues = 0, 0
    for number, line in enumerate(lines):
        if not line.startswith('ATOM') or line[17:21].strip() not in g_var.p_residues+list(g_var.alt_res_name):
            if chain == len(lengths)-1 and residues == lengths[chain]:
                break
            continue
        residue = line[17:27]
        if residue != last:
            last = residue
            if residues == lengths[chain]:
                if chain == len(lengths)-1:
                    break
                chain, residues = chain+1, 0
            residues += 1
        rows[chain].append(number)
    if chain != len(lengths)-1 or residues != lengths[chain]:
        print('WARNING: could not tell the protein chains apart in '+final_pdb+', it has no chain IDs')
        return
    for chain, numbers in enumerate(rows):
        xyz = np.array([[float(lines[n][i:i+8]) for i in (30, 38, 46)] for n in numbers])
        backbone = xyz[[lines[n][12:16].strip() in ('N', 'CA', 'C', 'O') for n in numbers]]
        xyz += nearest_image(backbone, np.array(g_var.backbone_coords[chain])[:,:3])
        for n, (x, y, z) in zip(numbers, xyz):
            lines[n] = lines[n][:21]+names[chain % len(names)]+lines[n][22:30]+'{:8.3f}{:8.3f}{:8.3f}'.format(x, y, z)+lines[n][54:]
        if not lines[numbers[-1]+1].startswith('TER'):
            lines[numbers[-1]] += 'TER\n'
    with open(final_pdb, 'w') as pdb_output:
        pdb_output.writelines(lines)

########################################################### RMSD

def cg_chain_lengths():
    """Residues in each CG protein chain, in order: how CG2AT's own protein files divide into chains."""
    return [len(g_var.backbone_coords[chain]) for chain in range(g_var.system['PROTEIN'])]

def write_RMSD():
    print('\nCalculating backbone RMSDs\n')
    RMSD={}
    de_novo_atoms, chain_count = read_in.read_in_atomistic(g_var.final_dir+'final_cg2at_de_novo.pdb', cg_chain_lengths()) ## reads in final pdb
    if chain_count != g_var.system['PROTEIN']:
        raise InputError('number of chains in atomistic protein input ('+str(chain_count)+') does not match CG representation ('+str(g_var.system['PROTEIN'])+')')
    RMSD_de_novo = RMSD_measure_de_novo(de_novo_atoms) ## gets rmsd of de novo

    seg_rmsd = None
    if g_var.user_at_input and 'PROTEIN' in g_var.cg_residues: 
        if g_var.args.o in ['all', 'align'] and os.path.exists(g_var.final_dir+'final_cg2at_aligned.pdb'):
            at_input_atoms, chain_count = read_in.read_in_atomistic(g_var.final_dir+'final_cg2at_aligned.pdb', cg_chain_lengths())
            RMSD_aligned = RMSD_measure_de_novo(at_input_atoms)   
            seg_rmsd = RMSD_measure_aligned(at_input_atoms)   

    with open(g_var.final_dir+'structure_quality.dat', 'w') as qual_out:   
        line_1   = ' chain    De novo BB RMSD ('+chr(197)+')'
        line_2   = ' -----    -------------------'
        if seg_rmsd is not None:
            line_1+= '    Aligned BB RMSD ('+chr(197)+')    Seg backbone RMSD ('+chr(197)+')'
            line_2+= '    -------------------    ---------------------'
        qual_out.write(line_1+'\n'+line_2+'\n')
        print(line_1+'\n'+line_2)
        write_warning = False
        for chain in RMSD_de_novo:
            line = ' {0:^5}{1:^28}'.format(str(chain), float(RMSD_de_novo[chain]))
            if seg_rmsd is not None:
                line += '{0:^18}'.format(float(RMSD_aligned[chain]))
                if chain in seg_rmsd:
                    line+= '{0:^28}'.format(', '.join(seg_rmsd[chain])) 
                    if '*' in ', '.join(seg_rmsd[chain]):
                        write_warning = True
            print(line)
            qual_out.write(line+'\n')
        if write_warning:
            print('\n * Segment alignments may have minor deviations due to either clashes or structure hybridisation.')
            qual_out.write('\n * Segment alignments may have minor deviations due to either clashes or structure hybridisation.')
        print('\n\nAll RMSDs have been saved in: \n'+g_var.final_dir+'structure_quality.dat\n')

def RMSD_measure_de_novo(structure_atoms):
    RMSD_dict = {}
    for chain in range(g_var.system['PROTEIN']):
        at_centers=[]
    #### runs through every residue and atom  
        for residue in structure_atoms[chain]:
        #### gets center of mass of each residue (note only backbone heavy atoms have a mass)
            at_centers_iter=[]
            for atom in structure_atoms[chain][residue].values():
                if atom['atom'] in g_var.res_top[atom['res_type']]['ATOMS']:
                    at_centers_iter.append(np.append(atom['coord'],atom['frag_mass']))
            if np.any(np.array(at_centers_iter)[:,3] > 0):
                at_centers.append(np.average(np.array(at_centers_iter)[:,:3], axis=0, weights=np.array(at_centers_iter)[:,3]))
            else:
                raise TopologyError('Missing masses for RMSD')

    #### checks that the number of residues in the chain are the same between CG and AT
        if len(at_centers) != len(g_var.backbone_coords[chain]):
            raise InputError('In chain '+str(chain)+' the atomistic input does not match the CG. CG residues: '+str(len(g_var.backbone_coords[chain]))+', AT residues: '+str(len(at_centers)))

        cg_center = np.mean(np.array(g_var.backbone_coords[chain])[:,:3], axis=0)
        at_align = np.array(at_centers) - (np.mean(np.array(at_centers), axis=0) - cg_center)
        at_align = RMSD_align(at_align, np.array(g_var.backbone_coords[chain])[:,:3])
        RMSD_dict[chain]=Calculate_RMSD(np.array(at_align), np.array(g_var.backbone_coords[chain])[:,:3])  #### stores RMSD in dictionary
    return RMSD_dict

def RMSD_align(coord_set_1, coord_set_2):
    center = np.mean(coord_set_2, axis=0)
    xyz_rot_apply=at_mod.kabsch_rotate(coord_set_1-center, coord_set_2-center)
    ali= []
    for at_val, atom in enumerate(coord_set_1):
        ali.append( at_mod.rotate_atom(atom, center, xyz_rot_apply) )
    return np.array(ali)

###non-standard RMSD calculation
#def Calculate_RMSD(C1, C2):
#    dist=np.sqrt((C1 - C2)**2)
#    return np.round(np.sqrt(np.mean(dist**2)),3) #### RMSD calculation

#### Standard RMSD calculation (per atom, not per coordinate so divides by N (atoms/residues), not 3N)
#### RMSD = sqrt( (1/N) * sum_i[(dx_i)^2 + (dy_i)^2 + (dz_i)^2] )
def Calculate_RMSD(C1, C2):                                       
    return np.round(np.sqrt(np.mean(np.sum((C1 - C2)**2, axis=1))), 3)    


def get_coordinates(input_coord, P_R, chain):
    coord_dict = {}
    for residue_val, residue in input_coord[chain].items():
        for seg_val, seg in enumerate(P_R):
            if seg_val not in coord_dict:
                coord_dict[seg_val]=[]
            if residue_val in seg:
                for atom in residue.values():
                    if atom['atom'] in g_var.res_top[atom['res_type']]['ATOMS'] and atom['res_type'] in g_var.p_residues:
                        coord_dict[seg_val].append(np.append(atom['coord'],atom['frag_mass']))
                break
    for segment in range(len(coord_dict)):
        coord_dict[segment] = np.array(coord_dict[segment])
    return coord_dict

def RMSD_measure_aligned(Final_structure):
    seg_rmsd={}
    total_initial, total_final = np.array([]),np.array([])
    for chain in g_var.atomistic_protein_input_aligned:
        initial_structure, chain_count = read_in.read_in_atomistic(g_var.working_dir+'PROTEIN/MIN/PROTEIN_aligned_'+str(chain)+'.pdb')
        P_R = []
        for key in g_var.atomistic_protein_input_aligned[chain].keys():
            P_R.append(np.arange(int(key.split(':')[0])-1, int(key.split(':')[1])))
        final_backbone = get_coordinates(Final_structure, P_R, chain)
        initial_backbone = get_coordinates(initial_structure, P_R, 0)
        seg_rmsd[chain]=[]
        for segment in range(len(final_backbone)):
            initial_backbone[segment][:,:3] += nearest_image(initial_backbone[segment][:,:3], final_backbone[segment][:,:3])
            initial_backbone_fitted = RMSD_align(initial_backbone[segment][:,:3],final_backbone[segment][:,:3])
            total_initial = np.append(total_initial, initial_backbone_fitted)
            total_final = np.append(total_final, final_backbone[segment][:,:3])
            RMSD_val = Calculate_RMSD(np.array(initial_backbone_fitted), final_backbone[segment][:,:3])
            if RMSD_val > 0.15:
                seg_rmsd[chain].append(str(RMSD_val)+' *')
            else:
                seg_rmsd[chain].append(str(RMSD_val))
    # print(Calculate_RMSD(total_initial, total_final))
    return seg_rmsd
