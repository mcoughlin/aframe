#!/bin/bash
#SBATCH --job-name=bns-svd-v3
#SBATCH --account=oz480
#SBATCH --partition=milan-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=/fred/oz480/mcoughli/runs/slurm_logs/bns_svd_v3_%j.out
#SBATCH --error=/fred/oz480/mcoughli/runs/slurm_logs/bns_svd_v3_%j.err

# BNS SVD v3: Shallow architecture + LayerNorm + larger batch
# Key fix: BatchNorm -> LayerNorm (BatchNorm caused train/eval
# output collapse, giving AUROC stuck at 0.5)
# 368K trainable params, batch_size=256, waveform_prob=0.5, min_SNR=30
# val_snr=30: validation signals rescaled to min SNR 30 for reliable AUROC

set -euo pipefail

echo "BNS SVD v3 Training (shallow + LayerNorm, NO BatchNorm)"
echo "  Config: configs/bns_svd_v3.yaml"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  Node: $(hostname)"
echo "  Date: $(date)"

module load gcccore/12.2.0 python/3.10.8 cuda/12.2.0

ENV_DIR="${ENV_DIR:-/fred/oz480/mcoughli/envs/aframe-bns}"
source "${ENV_DIR}/bin/activate"

mkdir -p /fred/oz480/mcoughli/runs/bns_svd_v3

cd /home/mcoughli/aframe/projects/train

python -u -m train fit \
    --config configs/bns_svd_v3.yaml

echo "Training complete at $(date)"
