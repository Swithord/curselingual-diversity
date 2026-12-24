#!/bin/bash
#SBATCH --job-name=test-smollm
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

source ~/curselingual/.venv/bin/activate
export HF_HOME=$SCRATCH/hf
export TOKENIZERS_PARALLELISM=false

cd ~/curselingual/scripts/pretrain_model
srun uv run python -u test_model.py
