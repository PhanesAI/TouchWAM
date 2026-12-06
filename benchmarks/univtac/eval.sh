#!/bin/sh
# Run benchmarks.univtac.evaluate in the simulator environment.
# That Python needs Isaac Lab/TacEx and TouchWAM's inference dependencies;
# set PYTHON_BIN, otherwise the active Conda environment is used.
set -eu
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
EVAL_PYTHON="${PYTHON_BIN:-${PYTHON:-}}"
if [ -z "$EVAL_PYTHON" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
        EVAL_PYTHON="$CONDA_PREFIX/bin/python"
    else
        EVAL_PYTHON=python
    fi
fi
if ! EVAL_PYTHON=$(command -v "$EVAL_PYTHON"); then
    printf 'Evaluation Python not found. Set PYTHON_BIN to the simulator environment Python.\n' >&2
    exit 127
fi
EVAL_BIN_DIR=$(CDPATH= cd -- "$(dirname -- "$EVAL_PYTHON")" && pwd)
export PATH="$EVAL_BIN_DIR:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export USE_TF="${USE_TF:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
fi
exec "$EVAL_PYTHON" -m benchmarks.univtac.evaluate "$@"
