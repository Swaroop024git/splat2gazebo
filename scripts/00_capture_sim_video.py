#!/usr/bin/env python3
"""
Renders a realistic indoor walkthrough video (data/sample_room_video.mp4)
directly from models/sample_room/model.sdf + its PBR textures using a
perspective-correct CUDA z-buffer rasterizer (PyTorch).

This guarantees deterministic, crisp synthetic footage inside a headless
Bubblewrap sandbox (no X11/EGL required) while matching the exact Gazebo
Harmonic room geometry in worlds/sample_room.sdf.
"""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.strip().split()]


def _load_room_boxes(model_sdf: Path):
    tree = ET.parse(model_sdf)
    root = tree.getroot()
    model_dir = model_sdf.parent
    boxes = []
    tex_cache: dict[str, np.ndarray] = {}

    for link in root.findall(".//link"):
        name = link.attrib.get("name", "box")
        pose_el = link.find("pose")
        pose = _parse_floats(pose_el.text) if pose_el is not None else [0, 0, 0, 0, 0, 0]
        cx, cy, cz, roll, pitch, yaw = pose
        vis = link.find("visual")
        if vis is None:
            continue
        size_el = vis.find(".//geometry/box/size")
        if size_el is None:
            continue
        sx, sy, sz = _parse_floats(size_el.text)

        tex = None
        rgb = np.array([0.7, 0.7, 0.7], dtype=np.float32)
        albedo_el = vis.find(".//material/pbr/metal/albedo_map")
        if albedo_el is not None and albedo_el.text:
            rel = albedo_el.text.strip()
            if rel not in tex_cache:
                p = model_dir / rel
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                tex_cache[rel] = arr
            tex = tex_cache[rel]
        else:
            diff_el = vis.find(".//material/diffuse")
            if diff_el is not None and diff_el.text:
                rgb = np.array(_parse_floats(diff_el.text)[:3], dtype=np.float32)

        boxes.append({
            "name": name,
            "center": np.array([cx, cy, cz], dtype=np.float32),
            "rpy": (roll, pitch, yaw),
            "size": np.array([sx, sy, sz], dtype=np.float32),
            "rgb": rgb,
            "tex": tex,
        })
    return boxes


def _euler_xyz_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx


def _build_quads(boxes):
    """Expand each SDF box into 6 world-space oriented quads with UV basis."""
    # Local faces: (normal, u_dir, v_dir, half_n, half_u, half_v)
    quads = []
    for b in boxes:
        R = _euler_xyz_to_R(*b["rpy"])
        c = b["center"]
        hx, hy, hz = b["size"] * 0.5
        face_defs = [
            (np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1]), hx, hy, hz),
            (np.array([-1, 0, 0]), np.array([0, -1, 0]), np.array([0, 0, 1]), hx, hy, hz),
            (np.array([0, 1, 0]), np.array([-1, 0, 0]), np.array([0, 0, 1]), hy, hx, hz),
            (np.array([0, -1, 0]), np.array([1, 0, 0]), np.array([0, 0, 1]), hy, hx, hz),
            (np.array([0, 0, 1]), np.array([1, 0, 0]), np.array([0, 1, 0]), hz, hx, hy),
            (np.array([0, 0, -1]), np.array([1, 0, 0]), np.array([0, -1, 0]), hz, hx, hy),
        ]
        for nl, ul, vl, hn, hu, hv in face_defs:
            n = (R @ nl.astype(np.float32))
            u = (R @ ul.astype(np.float32))
            v = (R @ vl.astype(np.float32))
            p0 = c + n * hn
            quads.append({
                "p0": p0,
                "n": n,
                "u": u,
                "v": v,
                "hu": float(hu),
                "hv": float(hv),
                "rgb": b["rgb"],
                "tex": b["tex"],
            })
    return quads


def _look_at(pos: np.ndarray, target: np.ndarray, up=np.array([0.0, 0.0, 1.0], dtype=np.float32)) -> np.ndarray:
    """Returns camera-to-world rotation matrix in OpenCV/COLMAP convention (+Z forward, +Y down, +X right)."""
    z_axis = target - pos
    z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-12)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)


def _render_frame(quads_gpu, pos_t: torch.Tensor, R_cw_t: torch.Tensor, ray_dirs_cam: torch.Tensor, H: int, W: int, light_pos: torch.Tensor) -> np.ndarray:
    """Vectorized ray-quad intersection across all room faces on GPU (super crisp & perspective-exact!)."""
    # World ray directions: (H*W, 3)
    dirs = (ray_dirs_cam @ R_cw_t.T)  # (N_pix, 3)
    N_pix = dirs.shape[0]
    best_t = torch.full((N_pix,), 1e6, device=dirs.device, dtype=torch.float32)
    best_rgb = torch.full((N_pix, 3), 0.15, device=dirs.device, dtype=torch.float32)

    for q in quads_gpu:
        n = q["n"]
        denom = dirs @ n
        # Only intersect front-facing or double-sided quads away from parallel
        valid = denom.abs() > 1e-5
        if not valid.any():
            continue
        p0_minus_o = q["p0"] - pos_t
        t = (p0_minus_o @ n) / torch.where(valid, denom, torch.ones_like(denom))
        hit = valid & (t > 0.05) & (t < best_t)
        if not hit.any():
            continue
        idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        rel = pos_t + dirs[idx] * t[idx, None] - q["p0"]
        u_coord = rel @ q["u"]
        v_coord = rel @ q["v"]
        inside = (u_coord.abs() <= q["hu"]) & (v_coord.abs() <= q["hv"])
        if not inside.any():
            continue
        idx2 = idx[inside]
        t2 = t[idx2]
        uc = (u_coord[inside] / (2.0 * q["hu"]) + 0.5).clamp(0.0, 1.0)
        vc = (0.5 - v_coord[inside] / (2.0 * q["hv"])).clamp(0.0, 1.0)

        if q["tex"] is not None:
            tex = q["tex"]
            th, tw = tex.shape[:2]
            px = (uc * (tw - 1)).long()
            py = (vc * (th - 1)).long()
            col = tex[py, px]
        else:
            col = q["rgb"].unsqueeze(0).expand(idx2.shape[0], 3)

        # Gentle indoor point-light shading + ambient so geometry reads naturally
        hit_pos = pos_t + dirs[idx2] * t2[:, None]
        lvec = light_pos - hit_pos
        ldist = lvec.norm(dim=-1, keepdim=True).clamp(min=0.4)
        ldir = lvec / ldist
        # Flip normal toward camera for lighting
        n_eff = n if float(torch.dot(n, -dirs[idx2[0]])) > 0 else -n
        ndotl = (ldir @ n_eff).clamp(min=0.0).unsqueeze(-1)
        atten = (1.0 / (1.0 + 0.06 * ldist * ldist)).clamp(0.35, 1.0)
        shade = 0.58 + 0.55 * ndotl * atten
        shaded = (col * shade).clamp(0.0, 1.0)

        best_t[idx2] = t2
        best_rgb[idx2] = shaded

    img = (best_rgb.reshape(H, W, 3).cpu().numpy() * 255.0).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def capture_video(out_video: Path, width: int = 640, height: int = 480, n_frames: int = 96, fps: int = 24):
    model_sdf = ROOT / "models" / "sample_room" / "model.sdf"
    boxes = _load_room_boxes(model_sdf)
    quads = _build_quads(boxes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    quads_gpu = []
    for q in quads:
        quads_gpu.append({
            "p0": torch.from_numpy(q["p0"]).to(device),
            "n": torch.from_numpy(q["n"]).to(device),
            "u": torch.from_numpy(q["u"]).to(device),
            "v": torch.from_numpy(q["v"]).to(device),
            "hu": q["hu"],
            "hv": q["hv"],
            "rgb": torch.from_numpy(q["rgb"]).to(device),
            "tex": torch.from_numpy(q["tex"]).to(device) if q["tex"] is not None else None,
        })

    # Pinhole camera (~70 deg horizontal FOV, typical phone wide lens)
    fx = width * 0.72
    fy = fx
    cx = width * 0.5
    cy = height * 0.5

    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ray_dirs_cam = torch.stack([(xx - cx) / fx, (yy - cy) / fy, torch.ones_like(xx)], dim=-1).reshape(-1, 3)
    ray_dirs_cam = ray_dirs_cam / ray_dirs_cam.norm(dim=-1, keepdim=True)

    light_pos = torch.tensor([0.0, 0.0, 2.7], device=device)

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))

    # Smooth 360-degree interior room walkthrough loop:
    # Camera moves along an inner ellipse looking OUTWARD slightly ahead so every wall,
    # corner, piece of furniture, rug, floor, and ceiling receives multi-view parallax!
    poses_meta = []
    for i in range(n_frames):
        th = 2.0 * math.pi * i / n_frames
        # Stay well inside furniture bounds while covering 360 deg + gentle height bob
        cam_pos = np.array([
            1.15 * math.cos(th),
            0.78 * math.sin(th),
            1.45 + 0.16 * math.sin(2.0 * th),
        ], dtype=np.float32)
        # Look diagonally across the room (full parallax on opposite walls + central coffee table/rug!)
        target = np.array([
            -2.4 * math.cos(th + 0.12),
            -1.9 * math.sin(th + 0.12),
            1.02 + 0.14 * math.cos(th),
        ], dtype=np.float32)
        R_c2w = _look_at(cam_pos, target)
        frame_bgr = _render_frame(
            quads_gpu,
            torch.from_numpy(cam_pos).to(device),
            torch.from_numpy(R_c2w).to(device),
            ray_dirs_cam,
            height,
            width,
            light_pos,
        )
        writer.write(frame_bgr)
        poses_meta.append({"frame": i, "cam_pos": cam_pos.tolist(), "target": target.tolist()})

    writer.release()
    meta_path = out_video.with_suffix(".json")
    meta_path.write_text(json.dumps({
        "width": width, "height": height, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "frames": n_frames, "fps": fps, "poses": poses_meta,
    }, indent=2))
    print(f"[capture_sim] Rendered {n_frames} frames ({width}x{height}) -> {out_video}")


def main():
    ap = argparse.ArgumentParser(description="Render sample room walkthrough video from SDF.")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sample_room_video.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args()
    capture_video(args.out.resolve(), args.width, args.height, args.frames, args.fps)


if __name__ == "__main__":
    main()
