#!/bin/bash
# Setup script for aframe BNS training environment on OzStar
#
# Usage:
#   bash scripts/setup_env.sh
#
# This script:
# 1. Loads required modules on OzStar
# 2. Installs uv and creates a virtualenv
# 3. Installs aframe and dependencies in dev mode

set -euo pipefail

ENV_DIR="${ENV_DIR:-/fred/oz480/mcoughli/envs/aframe-bns}"

echo "=== Loading modules ==="
module load gcccore/12.2.0 python/3.10.8 cuda/12.2.0

echo "=== Installing uv ==="
pip install --user uv

echo "=== Creating virtualenv at ${ENV_DIR} ==="
mkdir -p "$(dirname "${ENV_DIR}")"
uv venv "${ENV_DIR}" --python python3.10

echo "=== Activating virtualenv ==="
source "${ENV_DIR}/bin/activate"

echo "=== Installing aframe packages in dev mode ==="
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Install core libraries
uv pip install -e "${REPO_ROOT}/libs/architectures"
uv pip install -e "${REPO_ROOT}/libs/ledger"
uv pip install -e "${REPO_ROOT}/libs/utils"

# Install ml4gw (with GPU waveform support)
uv pip install -e "ml4gw[waveforms] @ git+https://github.com/ml4gw/ml4gw.git"

# Install the training project
uv pip install -e "${REPO_ROOT}/projects/train"

# Install additional dependencies for data fetching
uv pip install gwpy h5py

echo "=== Environment setup complete ==="
echo "Activate with: source ${ENV_DIR}/bin/activate"
