#!/bin/bash
#SBATCH --job-name=pretrain-smollm
#SBATCH --partition=short-unkillable
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=a100l:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-2%1
#SBATCH --output=logs/%x-%A_%a.out

# RUNS=("$@")
# LANG_IDS=${RUNS[$SLURM_ARRAY_TASK_ID]}

echo "Date: $(date)  Host: $(hostname)  Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  langs: $LANG_IDS  restart: ${SLURM_RESTART_COUNT:-0}"
source ~/curselingual/.venv/bin/activate  # use the project env, whatever shell submitted the job
export HF_HOME=$SCRATCH/hf
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd ~/curselingual/scripts/pretrain_model

# short-unkillable stops at 3h: 5 min before that, requeue the job and train_model.py resumes from the last checkpoint
trap 'echo "time limit, requeueing"; scontrol requeue $SLURM_JOB_ID' TERM
srun uv run torchrun --standalone --nproc_per_node=4 train_model.py --langs $LANG_IDS &
wait $!  # exit with the training status, so a crash shows as FAILED
