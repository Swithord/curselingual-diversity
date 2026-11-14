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
#SBATCH --array=0-16%1
#SBATCH --output=logs/%x-%A_%a.out

set -e
LANGS=(cs da de es fi hu it lt nl no pl pt ro sk sv tr vi)
LANG_ID=${LANGS[$SLURM_ARRAY_TASK_ID]}

echo "Date: $(date)  Host: $(hostname)  Job: $SLURM_ARRAY_JOB_ID_$SLURM_ARRAY_TASK_ID  lang: $LANG_ID  restart: ${SLURM_RESTART_COUNT:-0}"
export HF_HOME=$SCRATCH/hf
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd ~/curselingual-diversity/scripts

srun uv run torchrun --standalone --nproc_per_node=4 train_model.py --langs $LANG_ID