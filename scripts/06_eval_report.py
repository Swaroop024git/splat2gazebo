#!/usr/bin/env python3
"""
Stage 6: Quantitative & qualitative reconstruction evaluation report.

Combines sfm_stats.json, metrics.json, and gazebo_export.json into:
  - <run_dir>/quality_dashboard.png   (loss curve, val PSNR per view, opacity/scale hist, top-down map)
  - <run_dir>/QUALITY_REPORT.md       (structured metrics + automated bottleneck diagnosis)
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh


def _grade(val_psnr: float, reg_pct: float, med_opa: float) -> str:
    score = 0
    if val_psnr >= 26:
        score += 2
    elif val_psnr >= 21:
        score += 1
    if reg_pct >= 85:
        score += 2
    elif reg_pct >= 50:
        score += 1
    if med_opa >= 0.4:
        score += 2
    elif med_opa >= 0.2:
        score += 1
    if score >= 5:
        return "EXCELLENT"
    if score >= 3:
        return "GOOD"
    if score >= 2:
        return "FAIR"
    return "NEEDS IMPROVEMENT"


def generate_report(run_dir: Path) -> None:
    sfm = json.loads((run_dir / "sfm_stats.json").read_text()) if (run_dir / "sfm_stats.json").exists() else {}
    m = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    gz = json.loads((run_dir / "gazebo_export.json").read_text()) if (run_dir / "gazebo_export.json").exists() else {}

    ck = torch.load(run_dir / "splats.pt", map_location="cpu", weights_only=True)
    opas = torch.sigmoid(ck["opacities"]).numpy()
    scales = np.exp(ck["scales"].numpy()).max(axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="#181a20")
    for ax in axes.flat:
        ax.set_facecolor("#1e2128")
        ax.tick_params(colors="#d0d4dc")
        for sp in ax.spines.values():
            sp.set_color("#3a3f4b")

    # 1. Training loss curve
    lh = m.get("loss_history", [])
    if lh:
        xs = [p["step"] for p in lh]
        ys = [p["loss"] for p in lh]
        axes[0, 0].plot(xs, ys, color="#4fc3f7", lw=2)
        axes[0, 0].set_title("3DGS Training Loss (L1 + D-SSIM + Opacity Reg)", color="white")
        axes[0, 0].set_xlabel("Iteration", color="#ccc")
        axes[0, 0].set_ylabel("Loss", color="#ccc")

    # 2. Per-view Validation PSNR
    pv = m.get("per_view_val", [])
    if pv:
        names = [x["frame"].replace("frame_", "").replace(".jpg", "") for x in pv]
        psnrs = [x["psnr_db"] for x in pv]
        cols = ["#66bb6a" if p >= 24 else ("#ffa726" if p >= 19 else "#ef5350") for p in psnrs]
        axes[0, 1].bar(range(len(psnrs)), psnrs, color=cols)
        axes[0, 1].axhline(m.get("val_psnr_db", 0), color="white", ls="--", lw=1, label=f"Mean {m.get('val_psnr_db')} dB")
        axes[0, 1].set_xticks(range(len(names))[:: max(1, len(names) // 10)])
        axes[0, 1].set_xticklabels(names[:: max(1, len(names) // 10)], rotation=30, fontsize=8)
        axes[0, 1].set_title("Held-Out Validation PSNR per View", color="white")
        axes[0, 1].set_ylabel("PSNR (dB)", color="#ccc")
        axes[0, 1].legend(facecolor="#181a20", labelcolor="white")

    # 3. Gaussian Opacity Histogram
    axes[1, 0].hist(opas, bins=40, color="#ab47bc", alpha=0.85, edgecolor="#222")
    axes[1, 0].axvline(np.median(opas), color="#ffee58", ls="--", lw=1.5, label=f"Median={np.median(opas):.2f}")
    axes[1, 0].set_title("Filtered Gaussian Opacity Distribution (higher = less fog)", color="white")
    axes[1, 0].set_xlabel("Opacity (sigmoid)", color="#ccc")
    axes[1, 0].set_ylabel("Count", color="#ccc")
    axes[1, 0].legend(facecolor="#181a20", labelcolor="white")

    # 4. Top-down Gazebo Mesh Slice
    glb_path = run_dir / "gazebo_model" / "meshes" / "room_visual.glb"
    if glb_path.exists():
        tm = trimesh.load(str(glb_path), force="mesh")
        v = np.asarray(tm.vertices)
        c = np.asarray(tm.visual.vertex_colors)[:, :3] / 255.0
        mid = (v[:, 2] > 0.1) & (v[:, 2] < max(1.8, np.percentile(v[:, 2], 85)))
        if np.any(mid):
            axes[1, 1].scatter(v[mid, 0], v[mid, 1], c=c[mid], s=0.45, marker=".")
        axes[1, 1].set_aspect("equal")
        axes[1, 1].set_title(f"Top-Down Gazebo Mesh ({gz.get('voxel_size_cm', '?')} cm voxels)", color="white")
        axes[1, 1].set_xlabel("X (m)", color="#ccc")
        axes[1, 1].set_ylabel("Y (m)", color="#ccc")

    plt.tight_layout()
    dash_path = run_dir / "quality_dashboard.png"
    plt.savefig(dash_path, dpi=150)

    # Automated qualitative assessment
    reg_pct = float(sfm.get("registration_rate_pct", 0.0))
    val_psnr = float(m.get("val_psnr_db", 0.0))
    med_opa = float(np.median(opas))
    grade = _grade(val_psnr, reg_pct, med_opa)

    notes = []
    if sfm.get("traj_jump_ratio", 0) > 10:
        notes.append(f"- **Pose jumps detected** (`max/median = {sfm.get('traj_jump_ratio')}x`): some white-wall views likely snapped across the room.")
    if sfm.get("traj_collapsed_motion_pct", 0) > 25:
        notes.append(f"- **Low-parallax rotation segments** (`{sfm.get('traj_collapsed_motion_pct')}%` near-zero steps): walk sideways while turning instead of pivoting in place.")
    if med_opa < 0.25:
        notes.append(f"- **Residual haze** (`median opacity = {med_opa:.2f}`): increase `--steps` or `--opacity-reg`.")
    if not notes:
        notes.append("- Reconstruction metrics look healthy across SfM, 3DGS, and Gazebo mesh alignment.")

    report = f"""# 3DGS Reconstruction Quality Report — `{run_dir.name}`

**Overall Qualitative Grade:** **{grade}**

## 1. Structure-from-Motion (COLMAP)
| Metric | Value |
| :--- | :--- |
| Registered Frames | {sfm.get('registered_frames', '?')} / {sfm.get('total_frames', '?')} ({reg_pct}%) |
| Sparse 3D Points | {sfm.get('num_points3D', '?'):,} ({sfm.get('points_per_image', '?')} pts/view) |
| Mean Reprojection Error | {sfm.get('mean_reprojection_error_px', '?')} px |
| Trajectory Jump Ratio (max/med) | {sfm.get('traj_jump_ratio', '?')}x |
| Collapsed-Motion Steps | {sfm.get('traj_collapsed_motion_pct', '?')}% |

## 2. 3D Gaussian Splatting (Photometric & Model Health)
| Metric | Value |
| :--- | :--- |
| Val PSNR (mean / min / max) | {m.get('val_psnr_db', '?')} dB ({m.get('val_psnr_min_db', '?')} – {m.get('val_psnr_max_db', '?')} dB) |
| Train PSNR | {m.get('train_psnr_db', '?')} dB |
| Val SSIM | {m.get('val_ssim', '?')} |
| Val L1 / RMSE | {m.get('val_l1', '?')} / {m.get('val_rmse', '?')} |
| Gaussians (raw → filtered) | {m.get('raw_gaussians', '?'):,} → {m.get('filtered_gaussians', '?'):,} (-{m.get('floaters_removed_pct', '?')}% floaters) |
| Opacity (p10 / p50 / p90) | {m.get('filtered_opa_p10_p50_p90', '?')} |
| Opaque Gaussians (>0.5) | {m.get('filtered_pct_opaque_gt_05', '?')}% |
| High-Alpha Render Coverage (>0.9) | {m.get('pct_high_alpha_gt_09', '?')}% |
| Training Time / Peak VRAM | {m.get('train_seconds', '?')}s / {m.get('peak_vram_mb', '?')} MB |

## 3. Gazebo Mesh Geometry
| Metric | Value |
| :--- | :--- |
| Visual Mesh | {gz.get('vertices', '?'):,} verts / {gz.get('triangles', '?'):,} tris |
| Collision Mesh | {gz.get('collision_triangles', '?'):,} tris |
| TSDF Voxel Resolution | {gz.get('voxel_size_cm', '?')} cm |
| Estimated Room Size (X × Y × Z) | {gz.get('room_size_xyz_m', '?')} m |
| Surface Area | {gz.get('surface_area_m2', '?')} m² |
| Mesh-to-COLMAP Error (median / p90) | {gz.get('mesh_to_colmap_median_cm', '?')} cm / {gz.get('mesh_to_colmap_p90_cm', '?')} cm |
| COLMAP Points within 10 cm | {gz.get('pct_colmap_pts_within_10cm', '?')}% |

## 4. Automated Diagnosis
{chr(10).join(notes)}
"""
    (run_dir / "QUALITY_REPORT.md").write_text(report)
    print(f"[06_eval] Wrote {dash_path} and {run_dir / 'QUALITY_REPORT.md'} (Grade: {grade})")


def main():
    ap = argparse.ArgumentParser(description="Generate quantitative & qualitative evaluation report.")
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()
    generate_report(args.run_dir.resolve())


if __name__ == "__main__":
    main()
