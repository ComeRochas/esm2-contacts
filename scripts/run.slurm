#!/usr/bin/env bash
#SBATCH --job-name=esm2-contacts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

# Submit from the repository root, after preparing the HF cache on a connected node.
# Account, partition, virtual environment and GPU syntax depend on your site.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$MKL_NUM_THREADS"
export HF_HUB_OFFLINE=1
python -u run.py run --device cuda --offline --threads "$OMP_NUM_THREADS" "$@"
