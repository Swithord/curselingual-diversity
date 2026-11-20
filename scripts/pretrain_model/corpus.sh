#!/bin/bash
#SBATCH --job-name=corpus-splits
#SBATCH --partition=long-cpu
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%A_%a.out

# one array task per language, e.g. sbatch --array=0-5 scripts/pretrain_model/corpus.sh ca et cs lt es sl
set -e
LANGS=("$@")
LANG_ID=${LANGS[$SLURM_ARRAY_TASK_ID]}

echo "Date: $(date)  Host: $(hostname)  Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  lang: $LANG_ID"
source ~/curselingual/.venv/bin/activate  # use the project env, whatever shell submitted the job
export HF_HOME=$SCRATCH/hf
export HF_TOKEN_PATH=~/.cache/huggingface/token  # the login lives in the default HF folder
cd ~/curselingual/scripts/pretrain_model

srun uv run python -u corpus.py $LANG_ID
