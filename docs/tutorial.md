# From CG to all-atom with CG2AT-lite: a short tutorial

Three commands turn a high-resolution Martini 3 protein (`.pdb` and `.xtc`) into an all-atom CHARMM36 model. The steps are the same for one chain and for a complex of several chains.

The four steps below are for files with only the protein. If yours also hold lipids, water and ions, read [Membrane proteins and whole systems](#membrane-proteins-and-whole-systems) too.

The options are explained in full in the [README](../README.md).

## What you need

| File | What it is | Needed? |
| --- | --- | --- |
| `PROT_CG.pdb` | The CG protein: beads `N`, `CA`, `C`, `O` and side chains `SC1`, `SC2`, … | Yes |
| `PROT_CG.xtc` | The CG trajectory, with the same beads in the same order as the `.pdb` | Yes |
| `PROT_AA.pdb` | An all-atom structure of the same protein, for example the one the CG model was built from | Optional |

Every chain must be whole in the trajectory, not cut by the edge of the box. Replace `PROT` by your own name, for example `1UBQ`.

The software is Python 3.9 or newer and GROMACS 2020 or newer.

## Install once

```bash
python3 -m venv ~/cg2at-env
source ~/cg2at-env/bin/activate
```

Then clone this repository and install it. `ADDRESS` is what the **Code** button of its GitHub page shows. If you read this page in another branch than `main`, add `-b` and the name of that branch:

```bash
git clone ADDRESS cg2at-lite
cd cg2at-lite
pip install ".[refine]"
```

In every new terminal, activate the environment again and load GROMACS. Both of these must answer:

```bash
cg2at_lite -version
gmx --version
```

## Convert in four steps

### 1. Check your files

Go to the folder with your files and count the residues of the CG protein:

```bash
grep -c ' CA ' PROT_CG.pdb
```

The number must be the total of all chains that you want to convert. If it is the length of one chain of a dimer, your CG files hold only that chain.

### 2. Take the last frame of the trajectory

CG2AT-lite converts one frame. Choose `0` (System) when GROMACS asks for a group:

```bash
gmx trjconv -s PROT_CG.pdb -f PROT_CG.xtc \
    -dump 99999999 -o last.gro
```

`-dump` takes the frame nearest to a time in ps, so a time after the end gives the last frame. Give another time to convert another frame.

### 3. Add an all-atom reference (optional)

Put an all-atom structure of the same protein in the folder as `PROT_AA.pdb`. Its sequence must be the same as in the CG model; the residue numbers may differ. Hydrogens, water, ions and extra copies of a chain can stay in the file.

### 4. Convert

```bash
cg2at_lite -c last.gro -a PROT_AA.pdb \
    -refine PROT_CG.xtc -refine_top PROT_CG.pdb \
    -fg martini_3-2_nextgen_protein_charmm36 \
    -ff charmm36-cg2at -w tip3p \
    -loc PROT_out -silent
```

Without a reference, leave out `-a PROT_AA.pdb`. A protein of 228 residues takes about 4 minutes on 4 cores.

| Option | Meaning |
| --- | --- |
| `-c` | The CG frame to convert |
| `-a` | The all-atom reference |
| `-refine`, `-refine_top` | The CG trajectory, and a file with the names of its beads. The average φ/ψ angles of the trajectory guide the all-atom backbone |
| `-fg` | The fragments for the high-resolution Martini 3 protein |
| `-ff`, `-w` | The all-atom force field and water model |
| `-loc` | The output folder. Use a new name for each run; its path may not contain spaces |
| `-silent` | Do not ask about disulphide bonds: connect the pairs that are found |
| `-refine_step 1` | Read every frame instead of every 10th. Add this if your trajectory has fewer than about 1000 frames: at least 30 frames must be read |

## Which model to use

Everything you need is in `PROT_out/FINAL/`. Each model comes as `.pdb` and `.gro`.

| File | What it is | Use it when |
| --- | --- | --- |
| `final_cg2at_de_novo` | The refined model: built from the CG frame, with its φ/ψ angles held at the averages of the CG trajectory | You want the shape that the protein had in the CG simulation, without influence of a reference |
| `final_cg2at_aligned` | Your all-atom structure, moved onto the CG frame (only with `-a`) | You trust the details of the reference: best backbone, and cis prolines stay cis |
| `topol_final.top` | The CHARMM36 topology, for further simulations with GROMACS | You continue with all-atom MD |

## Check the quality

Look at the model on top of the CG frame first, for example in VMD:

```bash
vmd -m last.gro PROT_out/FINAL/final_cg2at_de_novo.pdb
```

Then look at the numbers:

| What | Where in `PROT_out/FINAL/` | What to look for |
| --- | --- | --- |
| Distance from the CG backbone | `structure_quality.dat`, column De novo | Small, and similar for all chains |
| Ramachandran favoured | `structure_quality_restrained.dat`, first table | The higher, the better. The aligned model is usually the best |
| Ramachandran outliers | The same table | Few. Look at the residues that are listed below the table |
| Cis peptide bonds | The same file, further down | None, except before proline in the aligned model |
| Inverted (D) amino acids | The same file, below the cis bonds | None |
| The plots | `ramachandran_restrained.png` | Most points in the dark blue areas |

The tables have three columns: **De novo** is the model before the refinement, **Restrained** is the refined model (`final_cg2at_de_novo`), and **Aligned** is `final_cg2at_aligned`.

A refined model with a low favoured value usually comes from the CG simulation: the refinement follows the average angles of the CG trajectory, also where these are unusual.

If the column Aligned of `structure_quality.dat` is above about 3 Å for a chain, the reference has another shape than the CG frame. The aligned model then has the shape of the reference and can be strained: use the refined model.

Residue numbers in the output start at 0 for each chain, so `ASN204` in the table is residue 205 of the chain.

## Dimers, trimers and tetramers

The commands are the same. CG2AT-lite converts every chain that is in your CG files, so a complex needs CG files that hold all of its chains.

- The chains of the reference can be in any order, and residues may be missing in it. Identical chains with different shapes are put on the CG chains with those shapes, and a line in the output says so.
- Each chain is fitted on its own. Add `-group all` to fit the whole reference as one rigid body instead. A warning is printed if it does not fit the CG frame that way.
- Chains that touch across the edge of the box are put next to each other.
- The final `.pdb` has the chain letters A, B, C, … in the order of the CG file, and the quality files have one line per chain.

While it runs, CG2AT-lite prints how many chains it found, for example `303 frames, 4 chains`.

## Membrane proteins and whole systems

CG2AT-lite converts everything in the `-c` file. If it holds lipids, water and ions, you get a complete all-atom system that you can continue in GROMACS.

The file names in this section show what is inside:

- **`SYSTEM` or `sys_`:** the whole system, which means protein, lipids, water and ions. `SYSTEM.tpr` and `SYSTEM.xtc` are the files of your CG simulation.
- **`PROT` or `prot_`:** only the protein.

| Option | File | What it holds |
| --- | --- | --- |
| `-c` | `sys_last.gro` | The whole system, one frame |
| `-a` | `PROT_AA.pdb` | Only the protein, all-atom. Lipids, water and ions are always built from the CG beads |
| `-refine` | `sys_center.xtc` | The whole system, the trajectory |
| `-refine_top` | `sys_last.gro` | The whole system: the same beads in the same order as in the `-refine` file |

A trajectory with only the protein works too. Then the `-refine_top` file must also hold only the protein.

### 1. Take a frame of the whole system

The first command puts the protein in the middle of the box: choose `Protein` for centering and `System` for output. Choose `System` again in the second:

```bash
gmx trjconv -s SYSTEM.tpr -f SYSTEM.xtc \
    -center -pbc mol -o sys_center.xtc
gmx trjconv -s SYSTEM.tpr -f sys_center.xtc \
    -dump 99999999 -o sys_last.gro
```

### 2. Convert with a second library

```bash
cg2at_lite -c sys_last.gro -a PROT_AA.pdb \
    -refine sys_center.xtc -refine_top sys_last.gro \
    -fg martini_3-2_nextgen_protein_charmm36 \
        martini_3-1_new_lipidome_charmm36 \
    -ff charmm36-cg2at -w tip3p \
    -loc SYSTEM_out -silent
```

CG2AT-lite takes each residue from the first library that has it, so the order after `-fg` matters:

| Order | Library | What it adds |
| --- | --- | --- |
| 1 | `martini_3-2_nextgen_protein_charmm36` | The high-resolution protein only |
| 2 | `martini_3-1_new_lipidome_charmm36` | Lipids, water and ions. Also needed for a soluble protein in water |
| 3 | `martini_3-0_charmm36` | Lipids with older names, for example cholesterol as `CHOL`. Add it only if a lipid is not found |

This command lists the lipids of a library:

```bash
cg2at_lite -info -fg martini_3-1_new_lipidome_charmm36
```

A system of 130,000 atoms takes about 65 minutes on 4 cores. Nearly all of that is the refinement MD.

### Large systems: refine the protein first

For a large box, split the conversion into two runs. The refinement MD then runs without the water and lipids. The 130,000 atoms take 15 minutes instead of 65 this way, with the same quality.

| Option | Run 1: only the protein | Run 2: the whole system |
| --- | --- | --- |
| `-c` | `prot_last.gro` | `sys_last.gro` |
| `-a` | `PROT_AA.pdb` | `prot_refined.pdb`, the result of run 1 |
| `-refine` | `sys_center.xtc` | Leave it out |
| `-refine_top` | `sys_last.gro` | Leave it out |

Run 1 converts only the protein, because `-c` holds only the protein. The two `-refine` files can still hold the whole system.

Run 1: take the protein out of the same frame and refine it:

```bash
echo Protein | gmx trjconv -s sys_last.gro \
    -f sys_last.gro -o prot_last.gro
cg2at_lite -c prot_last.gro -a PROT_AA.pdb \
    -refine sys_center.xtc -refine_top sys_last.gro \
    -fg martini_3-2_nextgen_protein_charmm36 \
    -ff charmm36-cg2at -w tip3p \
    -loc PROT_only -silent
cp PROT_only/FINAL/final_cg2at_de_novo.pdb prot_refined.pdb
```

Run 2: convert the whole system with the refined protein as the reference:

```bash
cg2at_lite -c sys_last.gro -a prot_refined.pdb -o align \
    -fg martini_3-2_nextgen_protein_charmm36 \
        martini_3-1_new_lipidome_charmm36 \
    -ff charmm36-cg2at -w tip3p \
    -loc SYSTEM_out -silent
```

The refined protein in its membrane and water is `final_cg2at_aligned` in `SYSTEM_out/FINAL/`.

### 3. Continue in all-atom MD

Minimise and equilibrate before the production run, with your own CHARMM36 settings in `em.mdp` and `eq.mdp`:

```bash
cd SYSTEM_out/FINAL
gmx grompp -f em.mdp -c final_cg2at_aligned.gro \
    -p topol_final.top -o em.tpr
gmx mdrun -deffnm em
gmx grompp -f eq.mdp -c em.gro -r em.gro \
    -p topol_final.top -o eq.tpr
gmx mdrun -deffnm eq
```

For a membrane, `eq.mdp` needs these lines. `-DPOSRES` holds the protein while the lipids and the water relax:

```
define           = -DPOSRES
tcoupl           = v-rescale
tc-grps          = Protein Non-Protein
tau-t            = 1 1
ref-t            = 310 310
pcoupl           = C-rescale
pcoupltype       = semiisotropic
tau-p            = 5
compressibility  = 4.5e-5 4.5e-5
ref-p            = 1 1
refcoord-scaling = com
```

Then remove `-DPOSRES` and equilibrate until the area of the box is stable.

## If something goes wrong

| Message or problem | What it means |
| --- | --- |
| `cg2at_lite: command not found` | Activate the environment again (see Install once) |
| `Cannot find a match for user supplied chain` | That chain of the reference is not used. This is harmless if the message ends with “another copy is used”; otherwise look for mutations or other residue names |
| `The bead … is missing from the fragment library` | The CG model has a residue or bead without all-atom fragment, or the protein library is not the first one after `-fg` |
| `… is not in the fragment database` | None of the libraries after `-fg` has this lipid, water or ion. Add the second or third library (see Membrane proteins and whole systems) |
| `cannot load CG trajectory with topology` | The files for `-refine` and `-refine_top` do not hold the same beads: one has the whole system and the other only the protein |
| `cannot find any solvent fragments` | Normal when your files hold only the protein |
| A proline that is cis in the crystal structure is trans | The CG model holds every peptide bond trans. Use the aligned model |

## Known limits

- A disulphide bond between two chains is not made; both cysteines are built reduced, and a warning is printed.
- There are no high-resolution fragments yet for protonated Asp and Glu, neutral Lys, hydroxyproline and D-amino acids.
- If your CG files hold only the protein, add water and ions yourself before all-atom MD.
