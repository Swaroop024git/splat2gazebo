# room-splat-gazebo

A **completely sandboxed** end-to-end pipeline that turns a smartphone room walkthrough video into a **3D Gaussian Splatting (3DGS)** reconstruction and a physics-ready **Gazebo Harmonic** simulation world.

```text
Video (.mov/.mp4) ─▶ Sharp Frames ─▶ pycolmap SfM ─▶ gsplat 3DGS ─▶ TSDF Mesh ─▶ Gazebo Harmonic
```

## Visualization

<!-- Replace assets/demo.gif with your room reconstruction GIF -->
![Room 3DGS to Gazebo Demo](assets/demo.gif)

---

## Features
- **Strict OS-Level Sandboxing (`bwrap`)**: Every processing and training stage runs inside [scripts/sandbox_run.sh](scripts/sandbox_run.sh) with `--unshare-net` (network disabled), read-only host `/usr`/`/etc`/`/opt`, hidden `$HOME`, isolated `.venv`, and direct NVIDIA GPU passthrough.
- **iPhone 10-bit HDR Support**: Automatically detects Apple HLG (`yuv420p10le`, BT.2020) and applies fixed-exposure HLG→SDR tone-mapping so wall colors stay consistent without per-frame brightness flicker.
- **3D Gaussian Splatting (`gsplat 1.5`)**: Fast CUDA training tuned for 6 GB VRAM GPUs, with post-training floater removal (`splats.ply` + `splats.pt`).
- **Gazebo Harmonic Export**: Renders dense RGB + Expected Depth directly from the trained Gaussians, fuses them with Open3D `UniformTSDFVolume` into a vertex-colored `.glb` visual mesh and decimated `.stl` collision mesh, auto-levels the floor to `z = 0`, and emits a ready-to-launch `room_gazebo.sdf`.
- **Quantitative & Qualitative Metrics**: Generates `QUALITY_REPORT.md`, `quality_dashboard.png`, and 4-panel validation comparisons (`Ground Truth | Render | Abs Error ×5 | Depth`), tracking PSNR, SSIM, L1/RMSE, floater ratio, opacity distribution, trajectory continuity, and Mesh-to-COLMAP geometric accuracy.
- **Built-in Sample Room**: Includes a textured synthetic Gazebo room (`worlds/sample_room.sdf`) and walkthrough renderer (`scripts/00_capture_sim_video.py`) to test the entire pipeline without recording a video first.

---

## Project Structure

```text
.
├── assets/                          # Place demo.gif / screenshots here
├── scripts/
│   ├── env.sh                       # Local cache & Gazebo path isolation
│   ├── sandbox_run.sh               # Bubblewrap (--unshare-net) sandbox wrapper
│   ├── run_pipeline.sh              # End-to-end pipeline runner
│   ├── 00_build_sample_room.py      # Synthetic textured Gazebo room generator
│   ├── 00_capture_sim_video.py      # Synthetic room walkthrough video renderer
│   ├── 01_extract_frames.py         # Sharp frame selector + HLG HDR->SDR
│   ├── 02_sfm_colmap.py             # pycolmap SfM + trajectory diagnostics
│   ├── 03_train_3dgs.py             # gsplat 3DGS trainer + floater cleanup
│   ├── 04_export_gazebo.py          # 3DGS RGB-D -> TSDF mesh -> Gazebo SDF
│   ├── 05_launch_gazebo.sh          # Launch Gazebo Harmonic inside sandbox
│   ├── 05_view_splats.py            # Local viser 3DGS web viewer (127.0.0.1)
│   └── 06_eval_report.py            # Quality dashboard & markdown report
├── models/sample_room/              # Synthetic sample room SDF + textures
├── worlds/sample_room.sdf           # Synthetic sample room Gazebo world
├── Dockerfile                       # Optional container blueprint
└── pyproject.toml
```

---

## Quick Start

### 1. Run with Your Room Video
```bash
./scripts/run_pipeline.sh /path/to/room_video.mov my_room \
  --target-frames 200 \
  --max-size 960 \
  --camera-model SIMPLE_RADIAL \
  --steps 12000 \
  --room-height 2.5
```

### 2. Explore in Gazebo Harmonic (Sandboxed)
```bash
./scripts/05_launch_gazebo.sh outputs/my_room/room_gazebo.sdf
```

### 3. Explore Live 3D Gaussian Splats (Local Web Viewer)
```bash
./scripts/sandbox_run.sh --allow-net -- python scripts/05_view_splats.py --run-dir outputs/my_room --port 8080
```
Open `http://127.0.0.1:8080` in your browser.

### 4. Test with the Built-In Sample Room
```bash
./scripts/sandbox_run.sh -- python scripts/00_build_sample_room.py
./scripts/sandbox_run.sh -- python scripts/00_capture_sim_video.py
./scripts/run_pipeline.sh data/sample_room_video.mp4 sample_room --steps 2500 --target-frames 72 --room-height 3.0
```

---

## Tips for Recording on iPhone
- Set **Settings → Camera → Record Video** to `1080p at 30 fps`, **HDR Video = OFF**, **Action Mode = OFF**, **Macro Control = OFF**.
- Use the **`1x`** lens only (never zoom mid-video) and hold **AE/AF LOCK** before walking.
- **Keep translating sideways** around the room instead of standing in one spot and rotating — continuous translation gives COLMAP strong stereo parallax.
- Close blinds/curtains on bright windows so outdoor scenery doesn't pull Gaussians outside the room.

---

## Requirements
- Ubuntu 22.04+ with NVIDIA GPU (tested on RTX 3060 6 GB, CUDA 12.1/12.2)
- `uv`, `bubblewrap` (`bwrap`), and **Gazebo Harmonic** (`gz sim`)
