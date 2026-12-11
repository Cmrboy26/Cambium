#!/bin/bash
################################################################################
# Cambium Parkour RL Training on Rosie (MSOE HPC)
# Runs 3D Conv3d PPO training on an NVIDIA T4 GPU with CUDA acceleration.
################################################################################

#SBATCH --job-name=cambium-parkour
#SBATCH --partition=teaching
#SBATCH --nodes=1
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=rosie/logs/parkour-%j.out
#SBATCH --error=rosie/logs/parkour-%j.err

set -uo pipefail

# 1. SLURM Submit Directory Resolution (NEVER use BASH_SOURCE in SLURM as it points to /var/spool/slurm!)
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
elif [ -d "$HOME/Cambium-Colten" ]; then
    REPO_ROOT="$HOME/Cambium-Colten"
elif [ -d "$HOME/Cambium" ]; then
    REPO_ROOT="$HOME/Cambium"
else
    REPO_ROOT="$(pwd)"
fi

cd "$REPO_ROOT"
mkdir -p rosie/logs

# 2. Load Rosie HPC Modules
module load cuda/current openmpi/current singularity/current StdEnv 2>/dev/null || true

# 3. Virtual Environment setup
VENV_DIR="$REPO_ROOT/rosie/.venv"
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    echo "=========================================================="
    echo "[SETUP] Building Python venv with CUDA PyTorch on Rosie..."
    echo "=========================================================="
    python3 -m venv --system-site-packages "$VENV_DIR" || python -m venv --system-site-packages "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install -q --upgrade pip 2>/dev/null || true
    pip install -q torch torchvision --extra-index-url https://download.pytorch.org/whl/cu124 2>/dev/null || pip install -q torch torchvision 2>/dev/null || true
    pip install -q fastapi uvicorn mcrcon numpy requests 2>/dev/null || true
    echo "[SETUP] Virtual environment setup complete!"
else
    source "$VENV_DIR/bin/activate"
fi

NODE_NAME=$(hostname)
echo "=========================================================="
echo "  Cambium Parkour GPU Training on Rosie"
echo "  Job ID:       $SLURM_JOB_ID"
echo "  Compute Node: $NODE_NAME"
echo "  Directory:    $REPO_ROOT"
echo "  GPU:          $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU')"
echo "  Start time:   $(date)"
echo ""
echo "  >>> TO VIEW LIVE 3D DASHBOARD ON YOUR LAPTOP, RUN: <<<"
echo "  ssh -N -L 8000:${NODE_NAME}:8000 rosie"
echo ""
echo "  Then open: http://localhost:8000"
echo "=========================================================="

export CAMBIUM_DEVICE="cuda"
export CAMBIUM_OBS_DIM=1714

# Clean up background server on exit
BACKEND_PID=""
cleanup() {
    if [ -n "$BACKEND_PID" ]; then
        echo "Stopping background backend (PID $BACKEND_PID)..."
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# 4. Start the FastAPI backend server on the compute node
python -m uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000 >> "$REPO_ROOT/rosie/logs/backend-${SLURM_JOB_ID}.log" 2>&1 &
BACKEND_PID=$!
sleep 5

# 5. Run the PPO Parkour Training on the GPU (Pure PPO RL)
python train_parkour.py --episodes 3000

echo "Parkour GPU training completed successfully: $(date)"
echo "Keeping dashboard server open. Cancel the SLURM job when finished viewing."
wait "$BACKEND_PID"
