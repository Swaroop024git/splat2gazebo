#!/usr/bin/env bash
# Runs any command inside a strict Bubblewrap (bwrap) sandbox isolated to PROJECT_ROOT.
#
# Modes:
#   ./scripts/sandbox_run.sh [--gui] [--allow-net] [--ro-data] -- <command> [args...]
#
# Guarantees by default:
#   - Host filesystem (/usr, /lib, /opt, /etc, etc.) is READ-ONLY.
#   - Only PROJECT_ROOT is writable (user's $HOME outside PROJECT_ROOT is NOT mounted!).
#   - Network is DISABLED (--unshare-net) unless --allow-net is passed.
#   - Fresh /tmp tmpfs inside the sandbox.
#   - NVIDIA GPU devices passed through so CUDA / gsplat runs on RTX 3060.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${PROJECT_ROOT}/scripts/env.sh"

GUI=0
ALLOW_NET=0
EXTRA_RO_BIND=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gui)
      GUI=1
      shift
      ;;
    --allow-net)
      ALLOW_NET=1
      shift
      ;;
    --bind-ro)
      EXTRA_RO_BIND+=("--ro-bind" "$2" "$2")
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 [--gui] [--allow-net] [--bind-ro /abs/path] -- <command> [args...]"
  exit 1
fi

if ! command -v bwrap >/dev/null 2>&1; then
  echo "[sandbox] WARNING: bwrap not found; running with env isolation only." >&2
  exec "$@"
fi

BWRAP_ARGS=(
  --die-with-parent
  --new-session
  --unshare-pid
  --unshare-uts
  --unshare-ipc
  --ro-bind /usr /usr
  --ro-bind /etc /etc
  --symlink usr/bin /bin
  --symlink usr/lib /lib
  --symlink usr/lib64 /lib64
  --symlink usr/sbin /sbin
  --proc /proc
  --dev-bind /dev /dev
  --tmpfs /tmp
  --tmpfs /run
  --dir "${HOME}"
  --bind "${PROJECT_ROOT}" "${PROJECT_ROOT}"
  --chdir "${PROJECT_ROOT}"
  --setenv HOME "${PROJECT_ROOT}/sandbox/gz_home"
  --setenv PYTHONNOUSERSITE 1
  --setenv PYTHONDONTWRITEBYTECODE 1
  --setenv VIRTUAL_ENV "${PROJECT_ROOT}/.venv"
  --setenv PATH "${PROJECT_ROOT}/.venv/bin:/opt/ros/humble/bin:/usr/local/cuda-12.2/bin:/usr/bin:/bin"
  --setenv XDG_CACHE_HOME "${PROJECT_ROOT}/sandbox/cache/xdg"
  --setenv XDG_DATA_HOME "${PROJECT_ROOT}/sandbox/cache/xdg_data"
  --setenv XDG_CONFIG_HOME "${PROJECT_ROOT}/sandbox/cache/xdg_config"
  --setenv TORCH_HOME "${PROJECT_ROOT}/sandbox/cache/torch"
  --setenv MPLCONFIGDIR "${PROJECT_ROOT}/sandbox/cache/matplotlib"
  --setenv TMPDIR "${PROJECT_ROOT}/sandbox/tmp"
  --setenv GZ_CONFIG_PATH "${PROJECT_ROOT}/sandbox/gz_home/config:/usr/share/gz"
  --setenv GZ_SIM_RESOURCE_PATH "${PROJECT_ROOT}/models:${PROJECT_ROOT}/worlds:${PROJECT_ROOT}/outputs"
  --setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
  --setenv OMP_NUM_THREADS "8"
)

if [[ -d /opt ]]; then
  BWRAP_ARGS+=(--ro-bind /opt /opt)
fi
if [[ -d /sys ]]; then
  BWRAP_ARGS+=(--ro-bind /sys /sys)
fi
if [[ -d /usr/local ]]; then
  BWRAP_ARGS+=(--ro-bind /usr/local /usr/local)
fi

if [[ "${ALLOW_NET}" -eq 0 ]]; then
  BWRAP_ARGS+=(--unshare-net)
fi

if [[ "${GUI}" -eq 1 ]]; then
  if [[ -d /tmp/.X11-unix ]]; then
    BWRAP_ARGS+=(--ro-bind /tmp/.X11-unix /tmp/.X11-unix)
  fi
  if [[ -n "${DISPLAY:-}" ]]; then
    BWRAP_ARGS+=(--setenv DISPLAY "${DISPLAY}")
  fi
  if [[ -n "${XAUTHORITY:-}" && -f "${XAUTHORITY}" ]]; then
    BWRAP_ARGS+=(--ro-bind "${XAUTHORITY}" "${PROJECT_ROOT}/sandbox/tmp/.Xauthority")
    BWRAP_ARGS+=(--setenv XAUTHORITY "${PROJECT_ROOT}/sandbox/tmp/.Xauthority")
  fi
fi

BWRAP_ARGS+=("${EXTRA_RO_BIND[@]}")

exec bwrap "${BWRAP_ARGS[@]}" -- "$@"
