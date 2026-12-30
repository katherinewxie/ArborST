#!/bin/bash -l
#SBATCH --account=XHX_LAB_GPU
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --job-name=method_h_morphology
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=runs/logs/%x-%A_%a.log
# HPC3 launcher. The recorded run used queue.sh on a workstation, so this file has not been run on HPC3.
#   n=$(python -m method_h_morphology.jobs list | wc -l)
#   sbatch --array=0-$((n-1))%50 method_h_morphology/slurm.sbatch
# Long wait: --partition=free-gpu32 --gres=gpu:L40S:1, then gpu or gpu32. A cancelled fit resumes from its last evaluation;
# resubmit the same indices. `select` calls run.sh, which needs the CPU environment named there.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda3/25.11.1
export PYTHONPATH="$PWD:$PWD/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
PY="${ARBORST_GPU_ENV:-$HOME/crsp/conda/envs/pancrearl}/bin/python"
job=$("$PY" -m method_h_morphology.jobs list | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
echo "$job on $(hostname) at $(date -u)"
exec "$PY" -B -u -m method_h_morphology.jobs run $job
