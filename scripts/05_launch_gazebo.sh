#!/usr/bin/env bash
# Launch Gazebo Harmonic inside the Bubblewrap sandbox with either:
#   ./scripts/05_launch_gazebo.sh worlds/sample_room.sdf
#   ./scripts/05_launch_gazebo.sh outputs/<run>/room_gazebo.sdf

set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORLD="${1:-${PROJECT_ROOT}/worlds/sample_room.sdf}"

if [[ ! -f "${WORLD}" ]]; then
  echo "World file not found: ${WORLD}" >&2
  exit 1
fi

WORLD_ABS="$(realpath "${WORLD}")"
exec "${PROJECT_ROOT}/scripts/sandbox_run.sh" --gui -- gz sim -r "${WORLD_ABS}"
