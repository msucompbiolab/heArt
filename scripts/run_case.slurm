#!/bin/bash --login
#SBATCH --job-name=fch_case
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=120G
#SBATCH --time=12:00:00
# Slurm wrapper around scripts/run_case.sh. Submit from the repository root:
#
#   CASE=baseline OUT=<output directory> ENV_PREFIX=<environment prefix> sbatch scripts/run_case.slurm
#
# ENV_PREFIX is the prefix created from env/conda-explicit.txt (README, step 1). Add the
# partition, account and node options your cluster needs on the sbatch command line.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${CASE:?set CASE=baseline|reduced_lv|reduced_rv}" "${OUT:?set OUT}" "${ENV_PREFIX:?set ENV_PREFIX}"
# Private compile cache on node-local disk.
export TMPDIR="${TMPDIR:-/tmp}/fch_${SLURM_JOB_ID:-$$}"; mkdir -p "${TMPDIR}"
export XDG_CACHE_HOME="${TMPDIR}/xdg"
export INSTANT_CACHE_DIR="${TMPDIR}/instant" DIJITSO_CACHE_DIR="${TMPDIR}/dijitso"
mkdir -p "${XDG_CACHE_HOME}" "${INSTANT_CACHE_DIR}" "${DIJITSO_CACHE_DIR}"
trap '[ -d "${TMPDIR}" ] && rm -rf "${TMPDIR}" || true' EXIT
# Activate the environment: its bin/ first on PATH, then its activation scripts.
export CONDA_PREFIX="${ENV_PREFIX}" PATH="${ENV_PREFIX}/bin:${PATH}"
set +u
for f in "${ENV_PREFIX}"/etc/conda/activate.d/*.sh; do [ -r "$f" ] && . "$f"; done
set -u
RANKS="${SLURM_NTASKS:-16}" OUT="${OUT}" "${ROOT}/scripts/run_case.sh" "${CASE}"
