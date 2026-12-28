#!/usr/bin/env python3
"""
Interactive local 3D Gaussian Splatting web viewer powered by viser.
Binds strictly to 127.0.0.1 so it stays local and sandboxed.

Usage:
  python scripts/05_view_splats.py --run-dir outputs/sample_room --port 8080
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import viser

C0 = 0.28209479177387814


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def main():
    ap = argparse.ArgumentParser(description="Interactive local 3DGS viewer (viser).")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    pt_path = args.run_dir.resolve() / "splats.pt"
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)

    means = ckpt["means"].numpy().astype(np.float32)
    scales = np.exp(ckpt["scales"].numpy()).astype(np.float32)
    quats = F.normalize(ckpt["quats"], dim=-1).numpy().astype(np.float32)
    opacities = torch.sigmoid(ckpt["opacities"]).numpy().astype(np.float32)[:, None]
    rgbs = np.clip(0.5 + C0 * ckpt["sh0"].numpy()[:, 0, :], 0.0, 1.0).astype(np.float32)

    # Filter nearly invisible Gaussians for snappy browser rendering
    keep = opacities[:, 0] > 0.03
    means, scales, quats, opacities, rgbs = means[keep], scales[keep], quats[keep], opacities[keep], rgbs[keep]

    R = _quat_wxyz_to_rotmat(quats)
    RS = R * scales[:, None, :]
    covariances = np.einsum("nij,nkj->nik", RS, RS).astype(np.float32)

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.set_up_direction("-y")
    server.scene.add_gaussian_splats(
        "/room_splats",
        centers=means,
        rgbs=rgbs,
        opacities=opacities,
        covariances=covariances,
    )
    print(f"[viewer] Serving {len(means)} Gaussians at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[viewer] Stopped.")


if __name__ == "__main__":
    main()
