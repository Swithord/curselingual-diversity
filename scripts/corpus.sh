#!/bin/bash
#SBATCH --job-name=corpus-splits
#SBATCH --partition=main-cpu
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out

set -e
echo "Date: $(date)  Host: $(hostname)  Job: $SLURM_JOB_ID  restart: ${SLURM_RESTART_COUNT:-0}"
export HF_HOME=$SCRATCH/hf
cd ~/curselingual-diversity/scripts

# srun uv run python -u run.py --finetune --task=nli --arch=modernbert --model_dir=models/yue-canto-corpus-modernbert-scratchY --tokenizer_dir=cantonese_tokenizer/canto_tokenizer_hf
srun uv run python -u corpus.py