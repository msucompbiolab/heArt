# A coupled 3D–0D four-chamber cardiac simulation

Finite-element mechanics of a four-chamber heart, solved in FEniCS, coupled to a closed-loop
lumped-parameter circulation. This repository holds the code, inputs and reference results
of the three simulations reported in the accompanying paper:

| case | what it is | beats |
|---|---|---|
| `baseline` | the baseline heart | 5 |
| `reduced_lv` | left-ventricular active stress reduced to 25 % | 3 |
| `reduced_rv` | right-ventricular active stress reduced to 25 % | 5 |

It contains only the modules these runs import, so everything you open is code they execute.

## Run the baseline

```bash
# 1. environment: legacy FEniCS/DOLFIN 2019.1.0 (not DOLFINx), Linux x86-64
micromamba create -p ./.venv -f env/conda-explicit.txt
micromamba activate ./.venv
pip install scipy==1.15.3

# 2. optional: check that the checkout is complete
python3 scripts/check_closure.py

# 3. run (16 MPI processes; about 6 h on one node, about 120 GB of memory requested)
RANKS=16 OUT=$PWD/outputs ./scripts/run_case.sh baseline

# 4. compare with the reference result
python3 scripts/compare_to_reference.py baseline outputs/fch_case03_v13s2-base/output_PV.csv
```

Under Slurm, step 3 becomes

```bash
CASE=baseline OUT=$PWD/outputs ENV_PREFIX=$PWD/.venv sbatch scripts/run_case.slurm
```

with the partition and account options of your cluster added to the `sbatch` command.

The run first inflates the unloaded heart to the end-diastolic filling pressures (about
15 minutes) and then simulates five 800 ms beats, about one hour per beat. The fifth beat is
the one reported. `compare_to_reference.py` prints the quantities of Table 2 of the paper
for that beat from the reference trace and from your run, and the largest difference
between the two traces. A beat count as third argument compares only the first beats, so a
run can be checked before it ends:

```bash
python3 scripts/compare_to_reference.py baseline outputs/fch_case03_v13s2-base/output_PV.csv 1
```

Results on a different number of processes or a different CPU agree with the reference to
round-off, not bit for bit.

## The reduced-contractility cases

```bash
RANKS=16 OUT=$PWD/outputs ./scripts/run_case.sh reduced_lv
python3 scripts/compare_to_reference.py reduced_lv outputs/fch_case03_v13s2l-redlv25/output_PV.csv

RANKS=16 OUT=$PWD/outputs ./scripts/run_case.sh reduced_rv
python3 scripts/compare_to_reference.py reduced_rv outputs/fch_case03_v13s2k40-redrv25/output_PV.csv
```

Each differs from the baseline in the peak active stress of one ventricle, its
end-diastolic filling pressures and its circulation file (`inputs/circulation/`). The
reduced-RV case also uses a volumetric penalty of 40 kPa instead of 20 kPa. All values are
in [`scripts/run_case.sh`](scripts/run_case.sh).

## What is here

```
demo/fch_baseline.py     driver: reads the command line, builds the configuration, calls the solver
orchestrate/             configuration of the four-chamber run
src/sim_protocols/       time loop, 3D–0D coupling (run_light.py), circulation model (circBiV.py)
src/mechanics/           mechanics problem (MEmodel3.py), passive and active laws, spring supports
src/ep/                  activation timing
src/utils/               nonlinear solver, mesh and boundary utilities, logging
calibration/params/      parameter schema
heartlog/                log formatting
configs/                 default material and circulation parameter set
inputs/mesh/unlc287/     unloaded four-chamber mesh with fibers (HDF5) and its passive stiffness
inputs/circulation/      circulation parameters and snapshot times of each case
reference/<case>/        pressure–volume trace of the reported run and its settings
scripts/                 run_case.sh, run_case.slurm, compare_to_reference.py, check_closure.py
env/conda-explicit.txt   exact packages of the reported runs (conda-forge, linux-64)
```

## Outputs

A run writes to `OUT/<case id>/`:

- `output_PV.csv`: time, volume and pressure of the four chambers (mL, Pa), volumes of the
  five vascular compartments and the four valve flows, one row per time step;
- `output_strain.csv`: chamber strains and annular excursions;
- `snapshots/`: displacement fields at the event times listed in `inputs/circulation/`;
- `Data.h5`, `restart_state.h5`: full fields and the restart state.

## Mesh

`inputs/mesh/unlc287/fch_clregion_whole.hdf5` is the unloaded reference configuration of
heart 03 of the four-chamber cohort of Strocchi et al. (2020), Zenodo
[10.5281/zenodo.3890034](https://doi.org/10.5281/zenodo.3890034), licensed CC BY 4.0. It was
re-meshed and given fibers with the pipeline archived at Zenodo
[10.5281/zenodo.20871241](https://doi.org/10.5281/zenodo.20871241) and then unloaded from the
end-diastolic state; it contains 75,827 tetrahedra, with coordinates in millimetres.
sha256: `30c97fd29382474a820882cbd04a6bbb64d7b5b2c2cf7e618c87e590b322b422`.

## Validation

[`VALIDATION.md`](VALIDATION.md) records what was rerun from a clean copy of this repository
and how closely it matched the reported runs.

## License and citation

This repository is released under the [MIT License](LICENSE). The mesh in `inputs/mesh/`
derives from the CC BY 4.0 dataset of Strocchi et al. (see [Mesh](#mesh)); reuse of the mesh
also requires attribution to that dataset.

If you use this code, please cite the accompanying paper ([`CITATION.cff`](CITATION.cff)):

> Ziaei-Rad V, Hager S, Campbell KS, Wenk JF, Lee L-C. A finite element computational
> framework coupling four-chamber heart mechanics with the systemic and pulmonary
> circulations. Research Square (preprint), 2026.
> [doi:10.21203/rs.3.rs-9204887/v1](https://doi.org/10.21203/rs.3.rs-9204887/v1)
