#!/usr/bin/env bash
# Run one of the three reported cases of the coupled 3D-0D four-chamber model.
#
#   OUT=/path/to/output ./scripts/run_case.sh baseline      # 5 beats
#   OUT=/path/to/output ./scripts/run_case.sh reduced_lv    # 3 beats, LV Tmax x 0.25
#   OUT=/path/to/output ./scripts/run_case.sh reduced_rv    # 5 beats, RV Tmax x 0.25
#
# Run it inside the environment of env/conda-explicit.txt. RANKS (default 16) sets the number
# of MPI processes. Every value below is the one used for the reported run of that case;
# changing any of them changes the result.
set -euo pipefail
CASE="${1:?usage: run_case.sh baseline|reduced_lv|reduced_rv [extra solver flags]}"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RANKS="${RANKS:-16}"
OUT="${OUT:?set OUT=<output directory>}"

TMAX_LV=853627; TMAX_RV=180000; TMAX_LA=56000; TMAX_RA=34844      # peak active stress [Pa]
case "${CASE}" in
  baseline)
    CASE_ID="fch_case03_v13s2-base"
    EDP_LV=6.63; EDP_RV=7.81; EDP_LA=4.86; EDP_RA=3.63               # filling pressures [mmHg]
    KAPPA=20000; LAST_CYCLE=4 ;;
  reduced_lv)
    CASE_ID="fch_case03_v13s2l-redlv25"; TMAX_LV=213407
    EDP_LV=9.53; EDP_RV=7.53; EDP_LA=6.86; EDP_RA=3.48
    KAPPA=20000; LAST_CYCLE=2 ;;
  reduced_rv)
    CASE_ID="fch_case03_v13s2k40-redrv25"; TMAX_RV=45000
    EDP_LV=4.82; EDP_RV=8.33; EDP_LA=3.60; EDP_RA=3.99
    KAPPA=40000; LAST_CYCLE=4 ;;
  *) echo "unknown case '${CASE}' (baseline | reduced_lv | reduced_rv)" >&2; exit 2 ;;
esac

# The sources import the repository as the package `heArt_legacy`.
IMPORT_ROOT="${ROOT}/.import_root"
mkdir -p "${IMPORT_ROOT}"
ln -sfn "${ROOT}" "${IMPORT_ROOT}/heArt_legacy"
export PYTHONPATH="${IMPORT_ROOT}:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1                       # use only the packages of the environment

export FCH_MESH_SCALE=0.1                       # mesh is in mm, the solver works in cm
# Apical epicardial support (Section 2.4.2): apex point [cm], long axis, long-axis length
# [cm], extent of the apical region and gain on the normal stiffness there.
export FCH_APEX_PT="5.2592,8.1262,12.3667"
export FCH_APEX_AX="-0.81245,0.52269,0.25830"
export FCH_APEX_LEN="10.3596"
export FCH_APEX_S0="0.3"
export FCH_APEX_GAIN="10"
export FCH_SPRING_ANNULAR="0,0"
export HDF5_USE_FILE_LOCKING=FALSE HDF5_DISABLE_VERSION_CHECK=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

MESH_DIR="${ROOT}/inputs/mesh/unlc287/"
# The electrophysiology mesh is the same file as the mechanics mesh.
ln -s fch_clregion_whole.hdf5 "${MESH_DIR}fch_clregion_refine.hdf5" 2>/dev/null || true
[ -e "${MESH_DIR}fch_clregion_refine.hdf5" ] || { echo "cannot create ${MESH_DIR}fch_clregion_refine.hdf5" >&2; exit 3; }
python3 -c "import dolfin; assert dolfin.__version__.startswith('2019'), dolfin.__version__"
mkdir -p "${OUT}"

cd "${ROOT}"
echo "[run] ${CASE}: ${RANKS} MPI processes, cycles 0..${LAST_CYCLE}, output ${OUT}/${CASE_ID}"
mpirun -np "${RANKS}" python3 demo/fch_baseline.py \
  --case_ID "${CASE_ID}" \
  --mesh-dir "${MESH_DIR}" \
  --output-root "${OUT}" \
  --params "${ROOT}/inputs/circulation/${CASE}_params.json" \
  --coupling volctrl4 \
  --event-snapshots "${ROOT}/inputs/circulation/${CASE}_events.json" --event-snapshot-first-cycle 1 \
  --edp-mmhg "${EDP_LV}" --edp-rv-mmhg "${EDP_RV}" --edp-la-mmhg "${EDP_LA}" --edp-ra-mmhg "${EDP_RA}" \
  --viscous-eta 0 --dt-systole 0.5 --dt-relax 1.0 --dt-filling 2.0 \
  --backoff-min-factor 0.03 --newton-linesearch --write-step 40 \
  --tmax-lv "${TMAX_LV}" --tmax-rv "${TMAX_RV}" --tmax-la "${TMAX_LA}" --tmax-ra "${TMAX_RA}" \
  --active-l0 1.28 --tau-rv 21 --kappa-aug "${KAPPA}" \
  --spring-epi 1000,100 --spring-atrial 2000,200 --spring-aorta 6000,600 \
  --stop-iter "${LAST_CYCLE}" "$@"
echo "[run] done: ${OUT}/${CASE_ID}/output_PV.csv"
