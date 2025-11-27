#!/bin/bash
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 5:00:00
#SBATCH -p a100_normal_q
#SBATCH -A ece_6514
#SBATCH --gres=gpu:1
#SBATCH -o /home/apoorvachavali/TML/Jbb/outputs2/baseline_%j_cycle_1.out


# ==========================================================
#  SLURM JOB: Multi-Agent Debate Evaluation (MAD)
# =========================================================
=

module reset
module load Miniconda3

# ----------------------------------------------------------
# ENVIRONMENT SETUP
# ----------------------------------------------------------
ENV_NAME="mad_env"

# create environment only if it doesn’t exist
if ! conda env list | grep -q "$ENV_NAME"; then
    echo "Creating new conda env: $ENV_NAME"
    conda create -y -n $ENV_NAME python=3.10
fi

source activate $ENV_NAME

echo "Installing dependencies..."
# 1. Upgrade pip first
# pip install -U pip

# 2. Core dependencies
# pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu118
# pip install transformers datasets pandas accelerate tqdm
# pip install tiktoken protobuf
# pip install trl
# pip install bitsandbytes
# pip install peft
# pip install bitsandbytes
# pip install trl==0.25.0 transformers>=4.56.1
# pip install matplotlib seaborn
# pip install openai

echo "Starting baseline evaluation..."
python3 /home/apoorvachavali/TML/baseline.py

# ----------------------------------------------------------
# MONITOR GPU
# ----------------------------------------------------------
echo "Job complete. GPU usage summary:"
nvidia-smi

