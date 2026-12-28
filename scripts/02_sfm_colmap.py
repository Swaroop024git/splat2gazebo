#!/usr/bin/env python3
"""
Stage 2: Structure-from-Motion (camera poses + sparse 3D point cloud) using pycolmap.

Supports real phone videos (with lens distortion -> auto-undistorted to pinhole)
and synthetic/simulation videos. Uses exhaustive matching for <=100 frames
(best indoor loop closure) and sequential matching for longer captures.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap
from plyfile import PlyData, PlyElement


def _export_sparse_ply(recon: pycolmap.Reconstruction, out_ply: Path) -> None:
    pts = list(recon.points3D.values())
    if not pts:
        return
    xyz = np.array([p.xyz for p in pts], dtype=np.float32)
    rgb = np.array([p.color for p in pts], dtype=np.uint8)
    verts = np.empty(
        len(pts),
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    verts["x"], verts["y"], verts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    verts["red"], verts["green"], verts["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(verts, "vertex")]).write(str(out_ply))


def run_sfm(
    run_dir: Path,
    camera_model: str = "SIMPLE_RADIAL",
    matcher: str = "auto",
    max_num_features: int = 8192,
    peak_threshold: float = 0.004,
    seq_overlap: int = 24,
) -> dict:
    frames_dir = run_dir / "frames"
    images = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))
    if len(images) < 4:
        raise RuntimeError(f"Need at least 4 frames in {frames_dir}, found {len(images)}")

    sfm_dir = run_dir / "colmap"
    if sfm_dir.exists():
        shutil.rmtree(sfm_dir)
    sfm_dir.mkdir(parents=True, exist_ok=True)
    db_path = sfm_dir / "database.db"
    sparse_dir = sfm_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Disable GPU SIFT if driver/CUDA mismatch ever occurs; CPU SIFT on 20 cores is very fast!
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = camera_model

    sift_opts = pycolmap.SiftExtractionOptions()
    sift_opts.max_num_features = max_num_features
    sift_opts.peak_threshold = peak_threshold
    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.sift = sift_opts

    print(f"[02_sfm] Extracting SIFT features from {len(images)} frames (camera_model={camera_model})...")
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(frames_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model=camera_model,
        reader_options=reader_opts,
        extraction_options=ext_opts,
        device=pycolmap.Device.cpu,
    )

    if matcher == "auto":
        matcher = "exhaustive" if len(images) <= 220 else "sequential"

    print(f"[02_sfm] Matching features ({matcher})...")
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(database_path=str(db_path), device=pycolmap.Device.cpu)
    else:
        pair_opts = pycolmap.SequentialPairingOptions()
        pair_opts.overlap = seq_overlap
        pair_opts.quadratic_overlap = True
        pycolmap.match_sequential(
            database_path=str(db_path),
            pairing_options=pair_opts,
            device=pycolmap.Device.cpu,
        )

    print("[02_sfm] Running incremental SfM mapping...")
    recons = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(frames_dir),
        output_path=str(sparse_dir),
    )
    if not recons:
        raise RuntimeError(
            "COLMAP failed to reconstruct the room. Tips: record slower with less motion blur, "
            "more overlap between frames, and keep textured objects in view."
        )

    # Note: pycolmap.incremental_mapping renumbers models on disk by descending size
    # (sparse/0 is the largest), so reload from disk instead of trusting dict key order.
    best_dir = max(
        [p for p in sparse_dir.iterdir() if p.is_dir()],
        key=lambda p: pycolmap.Reconstruction(str(p)).num_reg_images(),
    )
    recon = pycolmap.Reconstruction(str(best_dir))
    print(
        f"[02_sfm] Best model {best_dir.name}: {recon.num_reg_images()}/{len(images)} images registered, "
        f"{recon.num_points3D()} 3D points, mean reproj error={recon.compute_mean_reprojection_error():.3f} px"
    )

    # Undistort images to pinhole so 3DGS rasterizer gets exact distortion-free cameras
    undist_dir = sfm_dir / "undistorted"
    print("[02_sfm] Undistorting images to PINHOLE cameras...")
    pycolmap.undistort_images(
        output_path=str(undist_dir),
        input_path=str(best_dir),
        image_path=str(frames_dir),
        output_type="COLMAP",
    )

    # Reload undistorted reconstruction for exact exported stats
    final_recon = pycolmap.Reconstruction(str(undist_dir / "sparse"))
    sparse_ply = run_dir / "sparse_points.ply"
    _export_sparse_ply(final_recon, sparse_ply)

    # Trajectory health diagnostics
    reg_imgs = sorted(final_recon.images.values(), key=lambda i: i.name)
    ccs = []
    for im in reg_imgs:
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        ccs.append(-(cfw.rotation.matrix().T @ cfw.translation))
    ccs_np = np.array(ccs, dtype=np.float64)
    if len(ccs_np) > 1:
        steps = np.linalg.norm(np.diff(ccs_np, axis=0), axis=1)
        med_step = float(np.median(steps))
        p95_step = float(np.percentile(steps, 95))
        max_step = float(np.max(steps))
        jump_ratio = round(max_step / max(med_step, 1e-6), 2)
        collapsed_pct = round(float(np.mean(steps < max(med_step * 0.05, 1e-4)) * 100.0), 1)
    else:
        med_step = p95_step = max_step = jump_ratio = collapsed_pct = 0.0

    stats = {
        "total_frames": len(images),
        "registered_frames": int(final_recon.num_reg_images()),
        "registration_rate_pct": round(100.0 * final_recon.num_reg_images() / max(1, len(images)), 1),
        "num_points3D": int(final_recon.num_points3D()),
        "points_per_image": round(final_recon.num_points3D() / max(1, final_recon.num_reg_images()), 1),
        "mean_reprojection_error_px": round(float(final_recon.compute_mean_reprojection_error()), 4),
        "traj_median_step": round(med_step, 4),
        "traj_p95_step": round(p95_step, 4),
        "traj_max_step": round(max_step, 4),
        "traj_jump_ratio": jump_ratio,
        "traj_collapsed_motion_pct": collapsed_pct,
        "camera_model_input": camera_model,
        "matcher": matcher,
        "undistorted_dir": str(undist_dir),
        "sparse_ply": str(sparse_ply),
    }
    (run_dir / "sfm_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[02_sfm] Saved sparse point cloud -> {sparse_ply}")
    return stats


def main():
    ap = argparse.ArgumentParser(description="Run pycolmap SfM on extracted room frames.")
    ap.add_argument("--run-dir", type=Path, required=True, help="Output run directory containing frames/.")
    ap.add_argument("--camera-model", type=str, default="SIMPLE_RADIAL", help="COLMAP camera model.")
    ap.add_argument("--matcher", choices=["auto", "exhaustive", "sequential"], default="auto")
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--peak-threshold", type=float, default=0.004)
    ap.add_argument("--seq-overlap", type=int, default=24)
    args = ap.parse_args()
    run_sfm(
        args.run_dir.resolve(),
        args.camera_model,
        args.matcher,
        args.max_features,
        args.peak_threshold,
        args.seq_overlap,
    )


if __name__ == "__main__":
    main()
