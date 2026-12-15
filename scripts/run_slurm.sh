#!/bin/bash
#===============================================================================
# Euler3DImplicit SLURM Submission Script (Single-Node MPI)
#
# Usage:
#   sbatch [-p <partition>] [-n <ranks>] [-t HH:MM:SS] \
#       scripts/run_slurm.sh <config.yml> [output_dir]
#
#   sbatch [-p <partition>] [-n <ranks>] [-t HH:MM:SS] \
#       scripts/run_slurm.sh <config.yml> --output-dir <output_dir>
#
# Notes:
#   - <config.yml> is required; no default configuration is assumed.
#   - Output defaults to `<dirname(config.yml)>/output` and is created
#     automatically if it does not already exist.
#   - If you override SLURM's own log path via `sbatch -o <dir>/...`, SLURM
#     requires `<dir>` to exist before submission.
#   - Uses HYDRA_BOOTSTRAP=fork for bundled MPICH_jll within a single node
#     (--nodes=1). Multi-node allocations are rejected.
#
# Monitoring & Job Control:
#   squeue -u "$USER"
#   sacct -j <JOBID> --format=JobID,JobName,Partition,AllocCPUS,Elapsed,MaxRSS,State,ExitCode
#   scancel <JOBID>
#===============================================================================

#SBATCH --job-name=e3di
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=slurm_%x_%j.out

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  sbatch [sbatch options] scripts/run_slurm.sh <config.yml> [output_dir]
  sbatch [sbatch options] scripts/run_slurm.sh <config.yml> --output-dir <output_dir>

Arguments:
  <config.yml>              Path to simulation YAML configuration file (required).
  [output_dir]              Optional output directory override.
                            Defaults to `<dirname(config.yml)>/output`.
  --output-dir <dir>        Same as [output_dir] (also supports `--output-dir=<dir>`).
  -h, --help                Show this help message and exit.

Examples:
  sbatch -p <partition> -n 8 scripts/run_slurm.sh \
      examples/bump_channel_flow/bump_channel_flow_config.yml

  sbatch -p <partition> -n 10 -t 00:30:00 scripts/run_slurm.sh \
      examples/bump_channel_flow_refine/bump_channel_flow_refine_config.yml \
      --output-dir outputs/refine_run
EOF
}

die() {
    echo "Error: $*" >&2
    echo "" >&2
    usage >&2
    exit 1
}

CONFIG_PATH=""
OUTPUT_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --output-dir)
            if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                die "Missing or invalid directory value after --output-dir."
            fi
            if [[ -n "${OUTPUT_DIR}" ]]; then
                die "Output directory specified more than once."
            fi
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --output-dir=*)
            val="${1#*=}"
            if [[ -z "${val}" ]]; then
                die "Missing directory value in --output-dir=."
            fi
            if [[ -n "${OUTPUT_DIR}" ]]; then
                die "Output directory specified more than once."
            fi
            OUTPUT_DIR="${val}"
            shift
            ;;
        -*)
            die "Unknown option: $1"
            ;;
        *)
            if [[ -z "${CONFIG_PATH}" ]]; then
                CONFIG_PATH="$1"
            elif [[ -z "${OUTPUT_DIR}" ]]; then
                OUTPUT_DIR="$1"
            else
                die "Unexpected argument: $1"
            fi
            shift
            ;;
    esac
done

if [[ -z "${CONFIG_PATH}" ]]; then
    die "Missing required <config.yml> argument."
fi

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${SUBMIT_DIR}" || die "Cannot access submission directory: ${SUBMIT_DIR}"

if [[ ! -f "${CONFIG_PATH}" || ! -r "${CONFIG_PATH}" ]]; then
    die "Configuration file not found or not readable: ${CONFIG_PATH}"
fi

CONFIG_DIR="$(cd "$(dirname "${CONFIG_PATH}")" && pwd)"
CONFIG_ABS="${CONFIG_DIR}/$(basename "${CONFIG_PATH}")"

if [[ -z "${OUTPUT_DIR}" ]]; then
    OUTPUT_DIR="${CONFIG_DIR}/output"
fi

if [[ -e "${OUTPUT_DIR}" && ! -d "${OUTPUT_DIR}" ]]; then
    die "Output path exists and is not a directory: ${OUTPUT_DIR}"
fi

find_project_dir() {
    if [[ -n "${E3DI_PROJECT_DIR:-}" ]]; then
        if [[ -f "${E3DI_PROJECT_DIR}/Project.toml" && -f "${E3DI_PROJECT_DIR}/scripts/run.jl" ]]; then
            (cd "${E3DI_PROJECT_DIR}" && pwd)
            return 0
        fi
        return 1
    fi

    local dir="${SUBMIT_DIR}"
    while true; do
        if [[ -f "${dir}/Project.toml" && -f "${dir}/scripts/run.jl" ]]; then
            echo "${dir}"
            return 0
        fi
        local parent
        parent="$(dirname "${dir}")"
        [[ "${parent}" == "${dir}" ]] && break
        dir="${parent}"
    done

    local script_root
    script_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd || true)"
    if [[ -n "${script_root}" && -f "${script_root}/Project.toml" && -f "${script_root}/scripts/run.jl" ]]; then
        echo "${script_root}"
        return 0
    fi
    return 1
}

PROJECT_DIR="$(find_project_dir)" || die "Could not locate Euler3DImplicit repository root (set E3DI_PROJECT_DIR or submit from inside the repo)."

NNODES="${SLURM_NNODES:-1}"
if ! [[ "${NNODES}" =~ ^[1-9][0-9]*$ ]]; then
    die "Invalid node count (SLURM_NNODES=${NNODES})."
fi
if [[ "${NNODES}" -gt 1 ]]; then
    die "This script uses single-node MPICH fork bootstrap (HYDRA_BOOTSTRAP=fork) and requires --nodes=1 (got SLURM_NNODES=${NNODES})."
fi

NP="${SLURM_NTASKS:-1}"
if ! [[ "${NP}" =~ ^[1-9][0-9]*$ ]]; then
    die "Invalid MPI rank count (SLURM_NTASKS=${NP})."
fi

# Ensure juliaup binary directory is available on compute nodes if present
if [[ -d "${HOME}/.juliaup/bin" && ":${PATH}:" != *":${HOME}/.juliaup/bin:"* ]]; then
    export PATH="${HOME}/.juliaup/bin:${PATH}"
fi

command -v julia >/dev/null 2>&1 || die "julia executable not found in PATH."

# Avoid C.UTF-8 locale warnings on older Linux distributions
if [[ "${LANG:-}" == "C.UTF-8" ]]; then
    if locale -a 2>/dev/null | grep -qiE '^en_US\.utf-?8$'; then
        export LANG=en_US.UTF-8
    else
        export LANG=C
    fi
fi

# Prevent BLAS/OpenMP/Julia thread oversubscription across MPI ranks
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_NUM_THREADS=1

# Launch bundled MPICH_jll ranks via fork inside the single-node SLURM allocation
# to avoid Hydra/SLURM PMIx conflicts
export HYDRA_BOOTSTRAP=fork
export HYDRA_RMK=user

mkdir -p "${OUTPUT_DIR}"
OUTPUT_ABS="$(cd "${OUTPUT_DIR}" && pwd)"

echo "============================================================"
echo "Euler3DImplicit SLURM Run"
echo "------------------------------------------------------------"
echo "Job ID      : ${SLURM_JOB_ID:-local}"
echo "Job Name    : ${SLURM_JOB_NAME:-manual}"
echo "Node        : $(hostname)"
echo "MPI Ranks   : ${NP}"
echo "Project Dir : ${PROJECT_DIR}"
echo "Config Path : ${CONFIG_ABS}"
echo "Output Dir  : ${OUTPUT_ABS}"
echo "Julia       : $(julia --version)"
echo "Start Time  : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "============================================================"

cd "${PROJECT_DIR}"
julia --project="${PROJECT_DIR}" scripts/run.jl "${CONFIG_ABS}" \
    --np "${NP}" \
    --output-dir "${OUTPUT_ABS}"

echo "============================================================"
echo "End Time    : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Outputs in  : ${OUTPUT_ABS}"
echo "============================================================"
