# Splat2Gazebo: Sandboxed Video-to-3DGS Room Mapping

<p align="center">
  <img src="assets/demo.gif" alt="Splat2Gazebo Demo" width="700"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.4+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/gsplat-1.5.1-blueviolet" alt="gsplat">
  <img src="https://img.shields.io/badge/Gazebo-Harmonic-orange" alt="Gazebo Harmonic">
  <img src="https://img.shields.io/badge/CUDA-12.1+-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Sandbox-Bubblewrap-blue" alt="Bubblewrap">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

<p align="center">
  An end-to-end, OS-sandboxed pipeline that reconstructs complete indoor rooms from smartphone video using 3D Gaussian Splatting (3DGS) and exports physics-ready worlds for Gazebo Harmonic.<br>
  Engineered for consumer 6 GB VRAM GPUs with automated quantitative and qualitative evaluation.
</p>

---

## Overview

Converting casual room walkthrough videos into simulation-ready 3D environments enables roboticists to test navigation, perception, and planning inside real spaces. `splat2gazebo` automates the full workflow:

- Sharp frame selection with automatic 10-bit Apple HLG HDR → SDR tone-mapping
- Camera pose estimation and sparse 3D reconstruction via `pycolmap`
- Differentiable 3D Gaussian Splatting training via `gsplat` with floater removal
- Multi-view RGB-D TSDF volume fusion into watertight Gazebo `.glb` + `.stl` meshes
- Strict Linux namespace sandboxing (`bwrap --unshare-net`) with zero host pollution

---

## Architecture

### Pipeline Flow

```text
Input Video (.mov / .mp4)
    │
    ▼
[01_extract_frames.py] ──▶ Sharpness selection + fixed-exposure HLG→SDR
    │
    ▼
[02_sfm_colmap.py]     ──▶ pycolmap SIFT + matching + bundle adjustment + undistortion
    │
    ▼
[03_train_3dgs.py]     ──▶ gsplat 3DGS training (L1 + D-SSIM) + floater cleanup
    │
    ├──────────────────────▶ [05_view_splats.py]  (Live interactive 3DGS viewer)
    ▼
[04_export_gazebo.py]  ──▶ 3DGS RGB+Depth → UniformTSDFVolume → GLB + STL + SDF
    │
    ├──────────────────────▶ [05_launch_gazebo.sh] (Gazebo Harmonic simulation)
    ▼
[06_eval_report.py]    ──▶ QUALITY_REPORT.md + quality_dashboard.png + error heatmaps
```

### Sandboxing Guarantees

Every processing, training, meshing, and evaluation command executes inside [scripts/sandbox_run.sh](scripts/sandbox_run.sh) using **Bubblewrap (`bwrap`)**:

| Isolation Layer | Enforcement |
|---|---|
| Filesystem | Host `/usr`, `/etc`, `/opt`, `/usr/local` mounted **read-only**; personal `$HOME` hidden |
| Network | Disabled by default (`--unshare-net`) during extraction, SfM, training, and meshing |
| Python Environment | Isolated `.venv` with `PYTHONNOUSERSITE=1` and local `sandbox/cache/` |
| Gazebo Runtime | `GZ_CONFIG_PATH` and `GZ_SIM_RESOURCE_PATH` scoped inside project directory |
| GPU Access | Direct `/dev/nvidia*` passthrough for CUDA training on RTX-class GPUs |

---

## Data Processing & Recording Guide

### Video Input & HLG HDR Handling

Smartphone videos (especially iPhone Dolby Vision / HLG `.mov`) are decoded via `PyAV`:
1. Detects 10-bit BT.2020 HLG (`color_trc == 18`) streams automatically.
2. Applies a **fixed-exposure** BT.2020 → BT.709 → sRGB tone curve (prevents per-frame brightness flicker that degrades 3DGS).
3. Splits the video into uniform temporal windows and retains the frame with the highest Laplacian variance in each window.

### Recommended iPhone Recording Settings

| Setting | Recommended Value | Reason |
|---|---|---|
| Resolution & FPS | `1080p at 30 fps` | Sharp frames without 60 fps low-light noise |
| HDR Video | **OFF** | Native SDR avoids tone-mapping compression loss |
| Lens | **`1x` Main only** | Single fixed focal length required by COLMAP |
| Action / Macro Mode | **OFF** | Prevents dynamic cropping and mid-video lens swaps |
| Exposure / Focus | **`AE/AF LOCK`** | Keeps wall colors consistent across lamps and windows |
| Walking Pattern | **Sideways translation** | Continuous translation creates strong stereo parallax; avoid pivoting in place |

---

## Training & Gazebo Export

### Quick Start

```bash
# Run full sandboxed pipeline on a room video
./scripts/run_pipeline.sh /path/to/room_video.mov my_room \
  --target-frames 200 \
  --max-size 960 \
  --camera-model SIMPLE_RADIAL \
  --steps 12000 \
  --room-height 2.5
```

### Memory & Quality Optimizations (6 GB VRAM)

| Technique | Effect |
|---|---|
| Training images kept on CPU | Reserves GPU VRAM strictly for Gaussian parameters and rasterization |
| `max_gaussians` cap (`450k`) | Prevents out-of-memory spikes on 6 GB cards (peak ~422 MB observed) |
| Gentle training cull (`prune_opa=0.008`) | Preserves low-gradient indoor walls during densification |
| Post-training floater cleanup | Removes low-opacity (`< 0.05`) and oversized/outlier Gaussians before meshing |
| Tight interior TSDF cube (`250³`) | Anchors `UniformTSDFVolume` to camera trajectory (~1.6 cm voxels) |

### Key Parameters

| Flag | Default | Description |
|---|---|---|
| `--target-frames` | `80` | Number of sharpest frames to extract (`150–200` recommended for full rooms) |
| `--max-size` | `1024` | Max image side length in pixels |
| `--camera-model` | `SIMPLE_RADIAL` | COLMAP camera model (`SIMPLE_RADIAL` or `OPENCV`) |
| `--steps` | `10000` | 3DGS training iterations (`12000+` recommended for real rooms) |
| `--room-height` | `auto` | Optional ceiling height in meters for metric scaling in Gazebo |

---

## Evaluation & Quantitative Results

Every run automatically generates `QUALITY_REPORT.md`, `quality_dashboard.png`, and 4-panel validation strips (`Ground Truth | 3DGS Render | Abs Error ×5 | Depth`).

### Benchmark Summary (RTX 3060 Laptop 6 GB, Sandboxed)

| Metric | Synthetic Gazebo Room (`sample_room`) | Real iPhone Room (`IMG_4895.mov`) |
|---|---|---|
| Registered Frames | `72 / 72` (`100%`) | `191 / 200` (`95.5%`) |
| Mean Reprojection Error | `0.786 px` | `0.493 px` |
| Training Iterations / Time | `2,500` / `33.9 s` | `12,000` / `437.7 s` |
| Peak GPU VRAM | `210.4 MB` | `422.1 MB` |
| Filtered Gaussians | `135,720` | `333,313` |
| Validation PSNR | `30.06 dB` | `22.52 dB` (`31.28 dB` max) |
| Validation SSIM | `0.9171` | `0.8168` |
| High-Alpha Render Coverage (`>0.9`) | — | `95.1%` |
| Gazebo Visual / Collision Tris | `119,999` / `24,999` | `120,000` / `25,000` |
| TSDF Voxel Resolution | — | `1.65 cm` |

---

## Visualization & Simulation

### Option 1 — Gazebo Harmonic (Physics Simulation)

```bash
./scripts/05_launch_gazebo.sh outputs/my_room/room_gazebo.sdf
```

### Option 2 — Interactive 3DGS Web Viewer (Local Only)

```bash
./scripts/sandbox_run.sh --allow-net -- python scripts/05_view_splats.py --run-dir outputs/my_room --port 8080
```

Open `http://127.0.0.1:8080` in your browser to orbit the photorealistic Gaussian splats.

### Option 3 — Built-In Sample Room Simulation

Test the complete pipeline end-to-end without recording a video:

```bash
./scripts/sandbox_run.sh -- python scripts/00_build_sample_room.py
./scripts/sandbox_run.sh -- python scripts/00_capture_sim_video.py
./scripts/run_pipeline.sh data/sample_room_video.mp4 sample_room --steps 2500 --target-frames 72 --room-height 3.0
```

---

## Project Structure

```text
splat2gazebo/
├── README.md
├── Dockerfile                         # Optional container blueprint
├── pyproject.toml
├── assets/
│   └── demo.gif                       # Visualization GIF slot
├── models/
│   └── sample_room/                   # Textured synthetic Gazebo room model
├── worlds/
│   └── sample_room.sdf                # Sample Gazebo Harmonic world
├── scripts/
│   ├── env.sh                         # Isolated cache & Gazebo path setup
│   ├── sandbox_run.sh                 # Bubblewrap (--unshare-net) runner
│   ├── run_pipeline.sh                # Full end-to-end orchestrator
│   ├── 00_build_sample_room.py        # Generate sample room SDF & textures
│   ├── 00_capture_sim_video.py        # Render synthetic walkthrough video
│   ├── 01_extract_frames.py           # Sharp frame selection + HLG->SDR
│   ├── 02_sfm_colmap.py               # pycolmap SfM + pose diagnostics
│   ├── 03_train_3dgs.py               # gsplat 3DGS trainer + floater removal
│   ├── 04_export_gazebo.py            # TSDF mesh fusion + Gazebo SDF export
│   ├── 05_launch_gazebo.sh            # Sandboxed Gazebo Harmonic launcher
│   ├── 05_view_splats.py              # Local viser 3DGS web viewer
│   └── 06_eval_report.py              # Quantitative dashboard & report
├── data/                              # Input videos (gitignored)
├── outputs/                           # Generated splats, meshes, reports (gitignored)
└── sandbox/                           # Runtime caches & Gazebo home (gitignored)
```

---

## Quick Reference

```bash
# 1 — Run full sandboxed mapping on a video
./scripts/run_pipeline.sh <video_path> <run_name> --target-frames 200 --steps 12000 --room-height 2.5

# 2 — Inspect quantitative report & plots
cat outputs/<run_name>/QUALITY_REPORT.md

# 3 — Launch Gazebo Harmonic world
./scripts/05_launch_gazebo.sh outputs/<run_name>/room_gazebo.sdf

# 4 — Launch local 3DGS web viewer
./scripts/sandbox_run.sh --allow-net -- python scripts/05_view_splats.py --run-dir outputs/<run_name> --port 8080
```

---

## Dependencies

- Ubuntu 22.04 LTS + NVIDIA GPU (CUDA 12.1+)
- `uv`, `bubblewrap` (`bwrap`), **Gazebo Harmonic** (`gz sim 8.x`)
- Python 3.10 (`torch==2.4.1+cu121`, `gsplat==1.5.1`, `pycolmap`, `open3d`, `viser`, `trimesh`, `plyfile`, `av`, `opencv-python-headless`, `scipy`, `matplotlib`)

---

## References

- Kerbl et al. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering* — SIGGRAPH
- Ye et al. (2024). *gsplat: An Open-Source Library for Gaussian Splatting*
- Schönberger & Frahm (2016). *Structure-from-Motion Revisited* — COLMAP

---

## License

MIT License
