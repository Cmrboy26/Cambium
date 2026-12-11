#!/bin/bash
################################################################################
# Cambium Showcase Stage 1 Parkour RL Training on Rosie (MSOE HPC)
# 200-Episode quick run strictly on Stage 1 flat rhythmic gaps:
# Max 2 running jumps in a row & Max 2 one-block gaps in a row.
################################################################################

#SBATCH --job-name=cambium-showcase
#SBATCH --partition=teaching
#SBATCH --nodes=1
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=rosie/logs/showcase-%j.out
#SBATCH --error=rosie/logs/showcase-%j.err

set -uo pipefail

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

module load cuda/current openmpi/current singularity/current StdEnv 2>/dev/null || true

VENV_DIR="$REPO_ROOT/rosie/.venv"
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    python3 -m venv --system-site-packages "$VENV_DIR" || python -m venv --system-site-packages "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install -q --upgrade pip 2>/dev/null || true
    pip install -q torch torchvision --extra-index-url https://download.pytorch.org/whl/cu124 2>/dev/null || pip install -q torch torchvision 2>/dev/null || true
    pip install -q fastapi uvicorn mcrcon numpy requests 2>/dev/null || true
else
    source "$VENV_DIR/bin/activate"
fi

NODE_NAME=$(hostname)
echo "=========================================================="
echo "  Cambium Stage 1 Showcase Run on Rosie (GPU)"
echo "  Job ID:       $SLURM_JOB_ID"
echo "  Compute Node: $NODE_NAME"
echo "  GPU:          $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU')"
echo "  Episodes:     200 (Stage 1 Flat Parkour)"
echo "  Constraints:  Max 2 Running Jumps & Max 2 1-Block Gaps"
echo "=========================================================="

export CAMBIUM_DEVICE="cuda"
export CAMBIUM_OBS_DIM=1714

BACKEND_PID=""
cleanup() {
    if [ -n "$BACKEND_PID" ]; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Start dashboard backend on compute node
python -m uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000 >> "$REPO_ROOT/rosie/logs/backend-${SLURM_JOB_ID}.log" 2>&1 &
BACKEND_PID=$!
sleep 5

# Run 200-Episode Stage 1 Showcase Training
python showcase_stage1_run.py --episodes 200 --device cuda

echo "Showcase training completed successfully: $(date)"
wait "$BACKEND_PID"
