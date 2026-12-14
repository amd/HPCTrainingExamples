#!/bin/bash
#SBATCH --job-name=rps-single-run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=rps_single_process_%j.out
#SBATCH --error=rps_single_process_%j.err

# ---------------------------------------------------------------------------
# Trace the single-process CIFAR-100 workload with the ROCm Systems Profiler.
# ---------------------------------------------------------------------------

set -e

# Resolve this script's dir; under sbatch prefer SLURM_SUBMIT_DIR. Submit from
# MLExamples/PyTorch_Profiling/rocm-systems-profiler/.
if [[ -n "${SLURM_SUBMIT_DIR}" ]]; then
    SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
    SCRIPT_DIR="$(dirname "$(readlink -fm "$0")")"
fi
PROFILER_TOP_DIR="$(dirname "${SCRIPT_DIR}")"
echo "SCRIPT_DIR=${SCRIPT_DIR}"
echo "PROFILER_TOP_DIR=${PROFILER_TOP_DIR}"

source "${PROFILER_TOP_DIR}/setup_rocm.sh"
rocprof-sys-run --version

# Distributed bootstrap variables expected by train_cifar_100.py (single rank).
export NPROCS=1
export MASTER_ADDR=${MASTER_ADDR:-$(hostname)}
# Derive a per-job port so concurrent jobs don't collide.
export MASTER_PORT=${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}

# Make sure the dataset is present before the traced step.
if [ ! -d "${PROFILER_TOP_DIR}/data/cifar-100-python" ]; then
    python3 "${PROFILER_TOP_DIR}/train_cifar_100.py" \
        --data-path "${PROFILER_TOP_DIR}/data" --download-only
fi

WORK_DIR="${MIOPEN_TMP_BASE}/${USER}-rps-${SLURM_JOB_ID}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

# Populate MIOpen caches before attaching the profiler.
srun -n 1 --gpus=1 --cpus-per-task=8 \
    python3 "${PROFILER_TOP_DIR}/train_cifar_100.py" \
        --batch-size 32 --max-steps 0 --num-workers 0 \
        --data-path "${PROFILER_TOP_DIR}/data"

ROCPROFSYS_USE_SAMPLING=false \
srun -n 1 --gpus=1 --cpus-per-task=8 \
    rocprof-sys-run --trace -- \
        python3 "${PROFILER_TOP_DIR}/train_cifar_100.py" \
            --batch-size 32 --max-steps 5 --num-workers 0 \
            --data-path "${PROFILER_TOP_DIR}/data"

rm -rf "${SCRIPT_DIR}/rocprofsys-python3-output"
cp -r rocprofsys-python3-output "${SCRIPT_DIR}/"
du -sh "${SCRIPT_DIR}/rocprofsys-python3-output"
