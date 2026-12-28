#!/usr/bin/env bash
# Sandboxed environment setup for room-3dgs-sim.
# Source this file: source scripts/env.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

# Isolate Python completely from user/system site packages
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export VIRTUAL_ENV="${PROJECT_ROOT}/.venv"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"

# Redirect all caches and temp files into project sandbox/
export XDG_CACHE_HOME="${PROJECT_ROOT}/sandbox/cache/xdg"
export XDG_DATA_HOME="${PROJECT_ROOT}/sandbox/cache/xdg_data"
export XDG_CONFIG_HOME="${PROJECT_ROOT}/sandbox/cache/xdg_config"
export UV_CACHE_DIR="${PROJECT_ROOT}/sandbox/cache/uv"
export PIP_CACHE_DIR="${PROJECT_ROOT}/sandbox/cache/pip"
export TORCH_HOME="${PROJECT_ROOT}/sandbox/cache/torch"
export MPLCONFIGDIR="${PROJECT_ROOT}/sandbox/cache/matplotlib"
export TMPDIR="${PROJECT_ROOT}/sandbox/tmp"
export GZ_CONFIG_PATH="${PROJECT_ROOT}/sandbox/gz_home/config:/usr/share/gz"
export GZ_SIM_RESOURCE_PATH="${PROJECT_ROOT}/models:${PROJECT_ROOT}/worlds:${PROJECT_ROOT}/outputs"
export GZ_HOME="${PROJECT_ROOT}/sandbox/gz_home"
export IGN_HOME="${PROJECT_ROOT}/sandbox/gz_home"

# GPU memory hygiene for 6 GB RTX 3060 Mobile
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# Ensure sandbox dirs exist
mkdir -p \
  "${XDG_CACHE_HOME}" "${XDG_DATA_HOME}" "${XDG_CONFIG_HOME}" \
  "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" "${TORCH_HOME}" \
  "${MPLCONFIGDIR}" "${TMPDIR}" "${GZ_CONFIG_PATH}" \
  "${PROJECT_ROOT}/data" "${PROJECT_ROOT}/outputs" \
  "${PROJECT_ROOT}/models" "${PROJECT_ROOT}/worlds"
