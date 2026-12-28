#!/usr/bin/env bash
# End-to-end sandboxed pipeline:
#   Room video -> sharp frames -> pycolmap SfM -> gsplat 3DGS -> TSDF mesh -> Gazebo Harmonic world
#
# Usage:
#   ./scripts/run_pipeline.sh <video_path> [run_name] [--steps 3000] [--target-frames 80] [--room-height 2.8]

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <video_path> [run_name] [--steps N] [--target-frames N] [--max-size N] [--camera-model MODEL] [--room-height M]"
  exit 1
fi

VIDEO_IN="$(realpath "$1")"
shift
RUN_NAME="room_$(date +%Y%m%d_%H%M%S)"
if [[ $# -gt 0 && "${1}" != --* ]]; then
  RUN_NAME="$1"
  shift
fi

STEPS=3000
TARGET_FRAMES=80
MAX_SIZE=1024
CAMERA_MODEL="SIMPLE_RADIAL"
ROOM_HEIGHT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    --target-frames) TARGET_FRAMES="$2"; shift 2 ;;
    --max-size) MAX_SIZE="$2"; shift 2 ;;
    --camera-model) CAMERA_MODEL="$2"; shift 2 ;;
    --room-height) ROOM_HEIGHT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

RUN_DIR="${PROJECT_ROOT}/outputs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

echo "============================================================"
echo "  room-3dgs-sim  (Sandboxed: bwrap --unshare-net)"
echo "  Video   : ${VIDEO_IN}"
echo "  Output  : ${RUN_DIR}"
echo "  Steps   : ${STEPS} | Frames: ${TARGET_FRAMES} | MaxSide: ${MAX_SIZE}"
echo "============================================================"

EXTRA_BIND=()
if [[ "${VIDEO_IN}" != "${PROJECT_ROOT}"/* ]]; then
  EXTRA_BIND+=(--bind-ro "${VIDEO_IN}")
fi

"${PROJECT_ROOT}/scripts/sandbox_run.sh" "${EXTRA_BIND[@]}" -- \
  python "${PROJECT_ROOT}/scripts/01_extract_frames.py" \
  --video "${VIDEO_IN}" --out "${RUN_DIR}" \
  --target-frames "${TARGET_FRAMES}" --max-size "${MAX_SIZE}"

"${PROJECT_ROOT}/scripts/sandbox_run.sh" -- \
  python "${PROJECT_ROOT}/scripts/02_sfm_colmap.py" \
  --run-dir "${RUN_DIR}" --camera-model "${CAMERA_MODEL}"

"${PROJECT_ROOT}/scripts/sandbox_run.sh" -- \
  python "${PROJECT_ROOT}/scripts/03_train_3dgs.py" \
  --run-dir "${RUN_DIR}" --steps "${STEPS}"

HEIGHT_ARGS=()
if [[ -n "${ROOM_HEIGHT}" ]]; then
  HEIGHT_ARGS=(--room-height "${ROOM_HEIGHT}")
fi
"${PROJECT_ROOT}/scripts/sandbox_run.sh" -- \
  python "${PROJECT_ROOT}/scripts/04_export_gazebo.py" \
  --run-dir "${RUN_DIR}" "${HEIGHT_ARGS[@]}"

"${PROJECT_ROOT}/scripts/sandbox_run.sh" -- \
  python "${PROJECT_ROOT}/scripts/06_eval_report.py" \
  --run-dir "${RUN_DIR}"

echo "============================================================"
echo "  DONE! Outputs in: ${RUN_DIR}"
echo "  - 3DGS splats     : ${RUN_DIR}/splats.ply"
echo "  - Preview video   : ${RUN_DIR}/preview_orbit.mp4"
echo "  - Gazebo world    : ${RUN_DIR}/room_gazebo.sdf"
echo "  Launch Gazebo     : ./scripts/05_launch_gazebo.sh ${RUN_DIR}/room_gazebo.sdf"
echo "  Launch 3DGS viewer: ./scripts/sandbox_run.sh --allow-net -- python scripts/05_view_splats.py --run-dir ${RUN_DIR}"
echo "============================================================"
