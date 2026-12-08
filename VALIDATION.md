# Validation record

The package was tested from a clean copy: an archive of the repository was unpacked on a
cluster, the environment was built from `env/conda-explicit.txt` with the README commands,
and the cases were run with `scripts/run_case.slurm` on 16 MPI processes. In the start-up
runs the loaded modules were listed: none came from outside the copy.

## Static checks

| check | result |
|---|---|
| `scripts/check_closure.py`: the package holds exactly the imported modules | pass |
| code fingerprint (`code_provenance` in `src/sim_protocols/fch_restart.py`) equals the value stored by the three reported runs, `5ba45101380b78970ccb13083cb10479` (`reference/<case>/run_fingerprint.json`) | pass |
| mesh md5 equals the value stored by the reported runs, `771ddd21085c0ba9fa3f1336ecd9e1ba` | pass |
| `scripts/compare_to_reference.py` applied to the reference traces returns the values of Table 2 | pass |

## Reruns

| case | what was rerun | agreement with the reported run |
|---|---|---|
| `baseline` | filling and the first complete beat (0 to 800 ms) | all quantities of the comparison script equal at printed precision; largest trace difference 1.4e-12 mL in volume and 2.5e-11 mmHg in chamber pressure |
| `reduced_lv` | filling and the first coupled time step | first trace row equal to 13 significant digits |
| `reduced_rv` | filling and the first coupled time step | first trace row equal to 13 significant digits |

First beat of the baseline, reference and rerun (`compare_to_reference.py baseline <trace> 1`):

| quantity | reference | rerun |
|---|---|---|
| LV peak pressure [mmHg] | 117.09 | 117.09 |
| LV EDV / ESV [mL] | 205.34 / 100.07 | 205.34 / 100.07 |
| LV EF [%] | 51.27 | 51.27 |
| RV peak pressure [mmHg] | 17.371 | 17.371 |
| RV EDV / ESV [mL] | 233.37 / 130.47 | 233.37 / 130.47 |
| RV EF [%] | 44.10 | 44.10 |
| Cardiac output [L/min] | 7.895 | 7.895 |
| Systemic systolic / diastolic pressure [mmHg] | 109.80 / 74.85 | 109.80 / 74.85 |
| Mean pulmonary pressure [mmHg] | 13.656 | 13.656 |

## Scope

The values of Table 2 are those of the last beat of each run. The reruns above were stopped
after the first beat (baseline) or the first time step (reduced cases); the later beats were
not rerun. The code fingerprint and the mesh of the rerun are those of the reported runs.

The reruns used numpy 2.2.6, the version in `env/conda-explicit.txt`.
