#!/usr/bin/env python3
"""
Stage 3: Train 3D Gaussian Splatting (3DGS) on GPU using gsplat 1.5,
with refined floater suppression, opacity regularization, post-training
floater filtering, and full quantitative + qualitative evaluation metrics.

Inputs:
  <run_dir>/colmap/undistorted/{images, sparse}

Outputs:
  <run_dir>/splats.ply          Standard 3DGS PLY (floater-filtered)
  <run_dir>/splats.pt           PyTorch checkpoint (used by 04_export_gazebo.py & viewer)
  <run_dir>/metrics.json        PSNR, SSIM, L1, RMSE, opacity/scale/floater stats, loss curve
  <run_dir>/renders/            4-panel comparison PNGs (GT | Render | Error x5 | Depth)
  <run_dir>/preview_orbit.mp4   Rendered walkthrough preview from trained 3DGS
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, rasterization
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from tqdm import trange

C0 = 0.28209479177387814


def _rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / C0


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device="cuda") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    win2d = g[:, None] * g[None, :]
    return win2d.expand(3, 1, window_size, window_size).contiguous()


def ssim_loss(img1: torch.Tensor, img2: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    """img1, img2: (1, 3, H, W) in [0, 1]. Returns scalar SSIM value."""
    pad = win.shape[-1] // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=3)
    mu2 = F.conv2d(img2, win, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1 = F.conv2d(img1 * img1, win, padding=pad, groups=3) - mu1_sq
    sig2 = F.conv2d(img2 * img2, win, padding=pad, groups=3) - mu2_sq
    sig12 = F.conv2d(img1 * img2, win, padding=pad, groups=3) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu12 + c1) * (2 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1 + sig2 + c2)
    return (num / den).mean()


def _load_colmap_dataset(undist_dir: Path, device: torch.device):
    recon = pycolmap.Reconstruction(str(undist_dir / "sparse"))
    img_root = undist_dir / "images"

    images, viewmats, Ks, sizes, names, cam_centers = [], [], [], [], [], []
    for img in sorted(recon.images.values(), key=lambda i: i.name):
        if not img.has_pose:
            continue
        p = img_root / img.name
        if not p.exists():
            continue
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        cam = recon.cameras[img.camera_id]
        fx, fy, cx, cy = (
            cam.params[:4]
            if len(cam.params) >= 4
            else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
        )
        h, w = rgb.shape[:2]
        sx, sy = w / float(cam.width), h / float(cam.height)
        K = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float32)

        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = cfw.rotation.matrix()
        T[:3, 3] = cfw.translation
        cam_center = -T[:3, :3].T @ T[:3, 3]
        cam_centers.append(cam_center)

        images.append(torch.from_numpy(rgb))
        viewmats.append(torch.from_numpy(T))
        Ks.append(torch.from_numpy(K))
        sizes.append((h, w))
        names.append(img.name)

    if len(images) < 3:
        raise RuntimeError(f"Loaded too few valid COLMAP images ({len(images)}) from {undist_dir}")

    cc = np.stack(cam_centers, axis=0)
    center = np.median(cc, axis=0)
    dists = np.linalg.norm(cc - center[None, :], axis=1)
    scene_scale = float(max(np.percentile(dists, 95) * 1.15, 1.0))

    pts = list(recon.points3D.values())
    xyz = np.array([p.xyz for p in pts], dtype=np.float32)
    rgb = np.array([p.color for p in pts], dtype=np.float32) / 255.0

    tree = cKDTree(xyz)
    d_nn, _ = tree.query(xyz, k=min(4, len(xyz)))
    mean_d = np.mean(d_nn[:, 1:], axis=1) if d_nn.shape[1] > 1 else np.full(len(xyz), 0.05, dtype=np.float32)
    mean_d = np.clip(mean_d, 1e-3, scene_scale * 0.15).astype(np.float32)

    return {
        "images": images,
        "viewmats": torch.stack(viewmats, dim=0).to(device),
        "Ks": torch.stack(Ks, dim=0).to(device),
        "sizes": sizes,
        "names": names,
        "cam_centers": cc,
        "cam_centroid": center,
        "scene_scale": scene_scale,
        "init_xyz": xyz,
        "init_rgb": rgb,
        "init_scale": mean_d,
    }


def _export_ply(tensors: dict[str, torch.Tensor], out_ply: Path) -> None:
    means = tensors["means"].detach().cpu().numpy()
    scales = tensors["scales"].detach().cpu().numpy()
    quats = F.normalize(tensors["quats"].detach(), dim=-1).cpu().numpy()
    opacities = tensors["opacities"].detach().cpu().numpy()
    sh0 = tensors["sh0"].detach().cpu().numpy()
    shN = tensors["shN"].detach().cpu().numpy()

    normals = np.zeros_like(means)
    f_dc = sh0.reshape(means.shape[0], 3)
    f_rest = shN.transpose(0, 2, 1).reshape(means.shape[0], -1)

    dtype_list = (
        [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
        + [(f"f_dc_{i}", "f4") for i in range(f_dc.shape[1])]
        + [(f"f_rest_{i}", "f4") for i in range(f_rest.shape[1])]
        + [("opacity", "f4")]
        + [(f"scale_{i}", "f4") for i in range(3)]
        + [(f"rot_{i}", "f4") for i in range(4)]
    )
    arr = np.empty(means.shape[0], dtype=dtype_list)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    arr["nx"], arr["ny"], arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    for i in range(f_dc.shape[1]):
        arr[f"f_dc_{i}"] = f_dc[:, i]
    for i in range(f_rest.shape[1]):
        arr[f"f_rest_{i}"] = f_rest[:, i]
    arr["opacity"] = opacities
    for i in range(3):
        arr[f"scale_{i}"] = scales[:, i]
    for i in range(4):
        arr[f"rot_{i}"] = quats[:, i]

    PlyData([PlyElement.describe(arr, "vertex")]).write(str(out_ply))


@torch.no_grad()
def _render_view(tensors, viewmat, K, h, w, sh_degree: int):
    colors = torch.cat([tensors["sh0"], tensors["shN"]], dim=1)
    renders, alphas, _ = rasterization(
        means=tensors["means"],
        quats=F.normalize(tensors["quats"], dim=-1),
        scales=torch.exp(tensors["scales"]),
        opacities=torch.sigmoid(tensors["opacities"]),
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=w,
        height=h,
        sh_degree=sh_degree,
        packed=False,
        render_mode="RGB+ED",
    )
    rgb = renders[0, :, :, :3].clamp(0.0, 1.0)
    depth = renders[0, :, :, 3]
    return rgb, depth, alphas[0, :, :, 0]


@torch.no_grad()
def _filter_floaters(
    params: dict[str, torch.nn.Parameter],
    cam_centroid: np.ndarray,
    scene_scale: float,
    min_opacity: float = 0.05,
    max_scale_ratio: float = 0.08,
    max_dist_ratio: float = 3.5,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Post-training floater cleanup (removes smoke, oversized blobs, and far outliers)."""
    opa = torch.sigmoid(params["opacities"].detach())
    sc_max = torch.exp(params["scales"].detach()).max(dim=1).values
    centroid_t = torch.from_numpy(cam_centroid).to(params["means"].device, dtype=torch.float32)
    dist = torch.norm(params["means"].detach() - centroid_t[None, :], dim=1)

    max_scale = scene_scale * max_scale_ratio
    max_dist = max(scene_scale * max_dist_ratio, 6.0)
    keep = (opa >= min_opacity) & (sc_max <= max_scale) & (dist <= max_dist)
    # Safety: never wipe out more than 90% if thresholds are tight
    if int(keep.sum().item()) < max(500, int(0.1 * len(opa))):
        keep = opa >= min(min_opacity, 0.02)

    filtered = {k: v.detach()[keep] for k, v in params.items()}
    raw_n = int(len(opa))
    kept_n = int(keep.sum().item())
    stats = {
        "raw_gaussians": raw_n,
        "filtered_gaussians": kept_n,
        "floaters_removed": raw_n - kept_n,
        "floaters_removed_pct": round(100.0 * (raw_n - kept_n) / max(1, raw_n), 2),
        "raw_opa_p10_p50_p90": [round(float(x), 3) for x in np.percentile(opa.cpu().numpy(), [10, 50, 90])],
        "filtered_opa_p10_p50_p90": [
            round(float(x), 3) for x in np.percentile(torch.sigmoid(filtered["opacities"]).cpu().numpy(), [10, 50, 90])
        ],
        "filtered_pct_opaque_gt_05": round(
            float((torch.sigmoid(filtered["opacities"]) > 0.5).float().mean().item() * 100.0), 1
        ),
        "filtered_scale_p50_p90": [
            round(float(x), 4)
            for x in np.percentile(torch.exp(filtered["scales"]).max(dim=1).values.cpu().numpy(), [50, 90])
        ],
    }
    return filtered, stats


def train_3dgs(
    run_dir: Path,
    steps: int = 10000,
    sh_degree: int = 1,
    max_gaussians: int = 450000,
    val_stride: int = 8,
    prune_opa: float = 0.05,
    opacity_reg: float = 0.004,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for gsplat 3D Gaussian Splatting training.")

    undist_dir = run_dir / "colmap" / "undistorted"
    data = _load_colmap_dataset(undist_dir, device)
    n_imgs = len(data["images"])
    val_indices = set(range(0, n_imgs, max(1, val_stride))) if n_imgs >= 16 else {0}
    train_indices = [i for i in range(n_imgs) if i not in val_indices]

    print(
        f"[03_train] Loaded {n_imgs} views ({len(train_indices)} train / {len(val_indices)} val), "
        f"{len(data['init_xyz'])} init pts, scene_scale={data['scene_scale']:.2f}, "
        f"steps={steps}, sh_degree={sh_degree}, prune_opa={prune_opa}"
    )

    n_pts = len(data["init_xyz"])
    k_sh = (sh_degree + 1) ** 2 - 1

    means = torch.nn.Parameter(torch.from_numpy(data["init_xyz"]).to(device))
    scales = torch.nn.Parameter(torch.log(torch.from_numpy(data["init_scale"])).unsqueeze(-1).repeat(1, 3).to(device))
    quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(n_pts, 1))
    opacities = torch.nn.Parameter(torch.full((n_pts,), -1.386, dtype=torch.float32, device=device))
    sh0 = torch.nn.Parameter(_rgb_to_sh0(torch.from_numpy(data["init_rgb"]).to(device)).unsqueeze(1))
    shN = torch.nn.Parameter(torch.zeros((n_pts, k_sh, 3), dtype=torch.float32, device=device))

    params = torch.nn.ParameterDict({
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh0": sh0,
        "shN": shN,
    })

    lr_scale = data["scene_scale"]
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * lr_scale, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3, eps=1e-15),
        "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0, eps=1e-15),
    }

    refine_stop = int(steps * 0.55)
    strategy = DefaultStrategy(
        prune_opa=prune_opa,
        grow_grad2d=0.0002,
        grow_scale3d=0.01,
        prune_scale3d=0.08,
        refine_start_iter=min(400, steps // 12),
        refine_stop_iter=refine_stop,
        reset_every=max(1000, steps // 4),
        refine_every=100,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=data["scene_scale"])

    win = _gaussian_window(11, 1.5, device=device)
    bg_color = torch.tensor([0.1, 0.1, 0.12], device=device)

    t0 = time.time()
    pbar = trange(steps, desc="3DGS train")
    loss_history = []
    last_loss = 0.0
    for step in pbar:
        idx = train_indices[np.random.randint(0, len(train_indices))]
        gt = data["images"][idx].to(device, non_blocking=True)
        h, w = data["sizes"][idx]
        viewmat = data["viewmats"][idx]
        K = data["Ks"][idx]

        active_sh = min(sh_degree, step // 1000)
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        opa_sig = torch.sigmoid(params["opacities"])

        renders, alphas, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=opa_sig,
            colors=colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=w,
            height=h,
            sh_degree=active_sh,
            packed=False,
            backgrounds=bg_color[None],
        )

        allow_refine = params["means"].shape[0] < max_gaussians
        if allow_refine:
            strategy.step_pre_backward(params, optimizers, strategy_state, step, info)

        pred = renders[0].clamp(0.0, 1.0)
        l1 = F.l1_loss(pred, gt)
        ssim_val = ssim_loss(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], win)
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)
        if opacity_reg > 0.0:
            # Encourage crisp solid surfaces vs hazy semi-transparent clouds
            loss = loss + opacity_reg * opa_sig.mean()

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in optimizers.values():
            opt.step()

        frac = step / max(1, steps - 1)
        lr_pos = lr_scale * (1.6e-4 * (0.01 ** frac))
        for pg in optimizers["means"].param_groups:
            pg["lr"] = lr_pos

        if allow_refine:
            strategy.step_post_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
                packed=False,
            )

        last_loss = float(loss.item())
        if step % 200 == 0 or step == steps - 1:
            loss_history.append({"step": int(step), "loss": round(last_loss, 5), "n": int(params["means"].shape[0])})
            pbar.set_postfix(loss=f"{last_loss:.4f}", n=params["means"].shape[0], sh=active_sh)

    train_time = time.time() - t0

    # Post-training floater cleanup
    filtered, floater_stats = _filter_floaters(
        params,
        cam_centroid=data["cam_centroid"],
        scene_scale=data["scene_scale"],
        min_opacity=max(prune_opa, 0.05),
    )
    print(
        f"[03_train] Floater filter: kept {floater_stats['filtered_gaussians']:,} / "
        f"{floater_stats['raw_gaussians']:,} (-{floater_stats['floaters_removed_pct']}% floaters)"
    )

    # Validation metrics + 4-panel visual comparisons
    renders_dir = run_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    for old in renders_dir.glob("*.jpg"):
        old.unlink()

    val_psnrs, val_ssims, val_l1s, val_rmses, val_alphas, val_high_alpha = [], [], [], [], [], []
    per_view_metrics = []
    for k, idx in enumerate(sorted(val_indices)):
        h, w = data["sizes"][idx]
        gt = data["images"][idx].to(device)
        pred, depth, alpha = _render_view(filtered, data["viewmats"][idx], data["Ks"][idx], h, w, sh_degree)
        mse = F.mse_loss(pred, gt).item()
        l1_v = F.l1_loss(pred, gt).item()
        psnr = -10.0 * math.log10(max(mse, 1e-8))
        ss = ssim_loss(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], win).item()
        rmse = math.sqrt(mse)
        a_mean = float(alpha.mean().item())
        a_hi = float((alpha > 0.9).float().mean().item() * 100.0)

        val_psnrs.append(psnr)
        val_ssims.append(ss)
        val_l1s.append(l1_v)
        val_rmses.append(rmse)
        val_alphas.append(a_mean)
        val_high_alpha.append(a_hi)
        per_view_metrics.append({"frame": data["names"][idx], "psnr_db": round(psnr, 2), "ssim": round(ss, 4)})

        # 4-panel: GT | Render | Abs Error x5 | Depth
        gt_u8 = (gt.cpu().numpy() * 255.0).astype(np.uint8)
        pr_u8 = (pred.cpu().numpy() * 255.0).astype(np.uint8)
        err_np = np.clip(np.abs(pred.cpu().numpy() - gt.cpu().numpy()).mean(axis=2) * 5.0, 0.0, 1.0)
        err_col = cv2.applyColorMap((err_np * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        d_np = depth.cpu().numpy()
        d_max = np.percentile(d_np[d_np > 0], 98) if np.any(d_np > 0) else 1.0
        d_norm = np.clip(d_np / max(d_max, 1e-3), 0.0, 1.0)
        d_col = cv2.applyColorMap((d_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        panel = np.concatenate(
            [cv2.cvtColor(gt_u8, cv2.COLOR_RGB2BGR), cv2.cvtColor(pr_u8, cv2.COLOR_RGB2BGR), err_col, d_col], axis=1
        )
        cv2.imwrite(str(renders_dir / f"val_{k:02d}_compare.jpg"), panel)

    # Sample train PSNR on up to 16 training views to check generalization gap
    train_psnrs = []
    for idx in train_indices[:: max(1, len(train_indices) // 16)]:
        h, w = data["sizes"][idx]
        gt = data["images"][idx].to(device)
        pred, _, _ = _render_view(filtered, data["viewmats"][idx], data["Ks"][idx], h, w, sh_degree)
        mse = F.mse_loss(pred, gt).item()
        train_psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))

    h0, w0 = data["sizes"][0]
    preview_path = run_dir / "preview_orbit.mp4"
    writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w0, h0))
    for idx in range(n_imgs):
        pred, _, _ = _render_view(filtered, data["viewmats"][idx], data["Ks"][idx], h0, w0, sh_degree)
        bgr = cv2.cvtColor((pred.cpu().numpy() * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()

    out_ply = run_dir / "splats.ply"
    _export_ply(filtered, out_ply)

    out_pt = run_dir / "splats.pt"
    torch.save({
        "means": filtered["means"].cpu(),
        "scales": filtered["scales"].cpu(),
        "quats": F.normalize(filtered["quats"], dim=-1).cpu(),
        "opacities": filtered["opacities"].cpu(),
        "sh0": filtered["sh0"].cpu(),
        "shN": filtered["shN"].cpu(),
        "sh_degree": sh_degree,
        "scene_scale": data["scene_scale"],
    }, out_pt)

    means_np = filtered["means"].cpu().numpy()
    metrics = {
        "steps": steps,
        "sh_degree": sh_degree,
        "prune_opa": prune_opa,
        "opacity_reg": opacity_reg,
        "num_gaussians": int(means_np.shape[0]),
        **floater_stats,
        "train_seconds": round(train_time, 2),
        "final_loss": round(last_loss, 5),
        "train_psnr_db": round(float(np.mean(train_psnrs)), 2),
        "val_psnr_db": round(float(np.mean(val_psnrs)), 2),
        "val_psnr_min_db": round(float(np.min(val_psnrs)), 2),
        "val_psnr_max_db": round(float(np.max(val_psnrs)), 2),
        "val_psnr_std_db": round(float(np.std(val_psnrs)), 2),
        "val_ssim": round(float(np.mean(val_ssims)), 4),
        "val_l1": round(float(np.mean(val_l1s)), 4),
        "val_rmse": round(float(np.mean(val_rmses)), 4),
        "mean_render_alpha": round(float(np.mean(val_alphas)), 3),
        "pct_high_alpha_gt_09": round(float(np.mean(val_high_alpha)), 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "bounds_min": [round(float(x), 3) for x in np.percentile(means_np, 2, axis=0)],
        "bounds_max": [round(float(x), 3) for x in np.percentile(means_np, 98, axis=0)],
        "per_view_val": per_view_metrics,
        "loss_history": loss_history,
        "splats_ply": str(out_ply),
        "preview_video": str(preview_path),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"[03_train] DONE in {train_time:.1f}s | {metrics['num_gaussians']} Gaussians | "
        f"val PSNR={metrics['val_psnr_db']} dB (train={metrics['train_psnr_db']}) | "
        f"SSIM={metrics['val_ssim']} | alpha>0.9={metrics['pct_high_alpha_gt_09']}% | "
        f"peak VRAM={metrics['peak_vram_mb']} MB"
    )
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train 3D Gaussian Splatting with gsplat.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--sh-degree", type=int, default=1)
    ap.add_argument("--max-gaussians", type=int, default=450000)
    ap.add_argument("--val-stride", type=int, default=8)
    ap.add_argument("--prune-opa", type=float, default=0.05)
    ap.add_argument("--opacity-reg", type=float, default=0.004)
    args = ap.parse_args()
    train_3dgs(
        args.run_dir.resolve(),
        args.steps,
        args.sh_degree,
        args.max_gaussians,
        args.val_stride,
        args.prune_opa,
        args.opacity_reg,
    )


if __name__ == "__main__":
    main()
