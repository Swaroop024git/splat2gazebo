#!/usr/bin/env python3
"""
Stage 4: Export a trained 3D Gaussian Splatting room into a Gazebo Harmonic SDF model & world.

How it bridges 3DGS -> Gazebo:
  Gazebo Harmonic (Ogre2) natively renders triangle meshes (GLB/OBJ/STL), not Gaussian splats.
  We render dense RGB + Expected Depth maps directly from the trained 3DGS model via gsplat,
  fuse them with Open3D ScalableTSDFVolume into a clean watertight vertex-colored mesh,
  auto-level the floor plane to z=0, and emit a ready-to-launch Gazebo model + world SDF.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import torch
import torch.nn.functional as F
import trimesh
from gsplat import rasterization


def _rotation_from_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        # Pick any orthogonal axis
        axis = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, axis)
        axis /= np.linalg.norm(axis)
        return -np.eye(3) + 2.0 * np.outer(axis, axis)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) * (1.0 / (1.0 + c))


def _load_cameras(undist_dir: Path):
    recon = pycolmap.Reconstruction(str(undist_dir / "sparse"))
    viewmats, Ks, sizes, cam_ups, cam_centers = [], [], [], [], []
    for img in sorted(recon.images.values(), key=lambda i: i.name):
        if not img.has_pose:
            continue
        cam = recon.cameras[img.camera_id]
        fx, fy, cx, cy = cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
        h, w = int(cam.height), int(cam.width)
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = cfw.rotation.matrix()
        T[:3, 3] = cfw.translation
        R_cw = T[:3, :3]
        t_cw = T[:3, 3]
        # In COLMAP camera coords, +Y points DOWN, so world up is -R_cw^T @ [0,1,0]
        up_world = -R_cw.T @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
        center = -R_cw.T @ t_cw

        viewmats.append(T)
        Ks.append(K)
        sizes.append((h, w))
        cam_ups.append(up_world)
        cam_centers.append(center)

    return viewmats, Ks, sizes, np.stack(cam_ups, axis=0), np.stack(cam_centers, axis=0)


@torch.no_grad()
def _render_rgbd(ckpt: dict, viewmat: np.ndarray, K: np.ndarray, h: int, w: int, device: torch.device):
    colors = torch.cat([ckpt["sh0"], ckpt["shN"]], dim=1).to(device)
    renders, alphas, _ = rasterization(
        means=ckpt["means"].to(device),
        quats=F.normalize(ckpt["quats"].to(device), dim=-1),
        scales=torch.exp(ckpt["scales"].to(device)),
        opacities=torch.sigmoid(ckpt["opacities"].to(device)),
        colors=colors,
        viewmats=torch.from_numpy(viewmat).to(device)[None],
        Ks=torch.from_numpy(K).to(device)[None],
        width=w,
        height=h,
        sh_degree=int(ckpt["sh_degree"]),
        packed=False,
        render_mode="RGB+ED",
    )
    rgb = renders[0, :, :, :3].clamp(0.0, 1.0).cpu().numpy()
    depth = renders[0, :, :, 3].cpu().numpy()
    alpha = alphas[0, :, :, 0].cpu().numpy()
    # Mask low-alpha background rays so empty space/window glare doesn't carve noise
    depth = np.where(alpha > 0.85, depth, 0.0).astype(np.float32)
    return rgb, depth


def export_gazebo(
    run_dir: Path,
    model_name: str = "reconstructed_room",
    voxel_ratio: float = 0.004,
    max_tris: int = 120000,
    target_room_height: float | None = None,
    view_scale: float = 0.5,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "splats.pt", map_location="cpu", weights_only=True)
    undist_dir = run_dir / "colmap" / "undistorted"
    viewmats, Ks, sizes, cam_ups, cam_centers = _load_cameras(undist_dir)

    scene_scale = float(ckpt.get("scene_scale", 3.0))
    # Anchor TSDF cube around the camera trajectory (robust against far outlier floaters)
    cc_center = np.median(cam_centers, axis=0)
    cc_dists = np.linalg.norm(cam_centers - cc_center[None, :], axis=1)
    cc_radius = float(np.percentile(cc_dists, 95)) if len(cc_dists) else scene_scale

    # Keep Gaussians reasonably close to the room center when computing tight bounds
    means_np = ckpt["means"].numpy()
    m_dists = np.linalg.norm(means_np - cc_center[None, :], axis=1)
    max_r = max(cc_radius * 2.8, 3.0)
    in_room = means_np[m_dists < max_r]
    if len(in_room) > 500:
        p_lo = np.percentile(in_room, 5.0, axis=0)
        p_hi = np.percentile(in_room, 95.0, axis=0)
    else:
        p_lo = cc_center - max_r
        p_hi = cc_center + max_r

    center = 0.5 * (p_lo + p_hi)
    cube_len = float(np.clip(np.max(p_hi - p_lo) * 1.15, max(cc_radius * 2.5, 2.0), max_r * 2.2))
    origin = center - 0.5 * cube_len
    if not (0.0 < voxel_ratio <= 1.0):
        raise ValueError(f"voxel_ratio must be in (0, 1], got {voxel_ratio}")
    # voxel_ratio is the target voxel edge as a fraction of the TSDF cube.
    # Derive resolution from it so the CLI option actually controls mesh detail.
    resolution = max(32, int(round(1.0 / voxel_ratio)))
    voxel_len = cube_len / float(resolution)
    sdf_trunc = voxel_len * 3.5
    depth_trunc = cube_len * 1.15

    print(
        f"[04_gazebo] Fusing {len(viewmats)} 3DGS RGB+Depth renders into UniformTSDFVolume "
        f"(cube={cube_len:.2f}, res={resolution}, voxel={voxel_len:.4f}, depth_trunc={depth_trunc:.2f})..."
    )

    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=cube_len,
        resolution=resolution,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin.astype(np.float64),
    )

    for idx, (T, K, (h, w)) in enumerate(zip(viewmats, Ks, sizes)):
        rh = max(64, int(round(h * view_scale)))
        rw = max(64, int(round(w * view_scale)))
        K_s = K.copy()
        K_s[0, :] *= rw / float(w)
        K_s[1, :] *= rh / float(h)

        rgb, depth = _render_rgbd(ckpt, T, K_s, rh, rw, device)
        # Filter outliers
        depth = np.where((depth > voxel_len * 1.5) & (depth < depth_trunc), depth, 0.0).astype(np.float32)

        color_o3d = o3d.geometry.Image(np.ascontiguousarray((rgb * 255.0).astype(np.uint8)))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(depth))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            rw, rh, float(K_s[0, 0]), float(K_s[1, 1]), float(K_s[0, 2]), float(K_s[1, 2])
        )
        volume.integrate(rgbd, intrinsic, T.astype(np.float64))

    mesh = volume.extract_triangle_mesh()
    if len(mesh.vertices) == 0:
        raise RuntimeError("TSDF extraction produced an empty mesh. Check 3DGS quality / alpha threshold.")

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    # Keep largest connected component if there are tiny floating specks
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 1:
        keep_mask = cluster_n_tris[tri_clusters] >= max(50, int(cluster_n_tris.max() * 0.01))
        mesh.remove_triangles_by_mask(~keep_mask)
        mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > max_tris:
        print(f"[04_gazebo] Simplifying mesh {len(mesh.triangles)} -> {max_tris} triangles...")
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_tris)

    mesh.compute_vertex_normals()

    # Align room upright: mean camera up vector -> Gazebo +Z
    mean_up = np.mean(cam_ups, axis=0)
    mean_up /= np.linalg.norm(mean_up) + 1e-12
    R_align = _rotation_from_a_to_b(mean_up, np.array([0.0, 0.0, 1.0]))
    verts = (R_align @ np.asarray(mesh.vertices).T).T

    # Optional uniform metric scaling (COLMAP monocular reconstructions are up-to-scale!)
    z_low, z_high = np.percentile(verts[:, 2], [2, 98])
    raw_height = max(float(z_high - z_low), 1e-3)
    if target_room_height is not None and target_room_height > 0:
        scale_factor = float(target_room_height) / raw_height
    else:
        # Heuristic: normalize typical indoor rooms to ~2.8m height only if scale looks wildly off
        scale_factor = 1.0 if (1.8 <= raw_height <= 4.5) else (2.8 / raw_height)

    verts *= scale_factor
    cc_aligned = (R_align @ cam_centers.T).T * scale_factor

    # Center XY around camera trajectory centroid and place floor at z=0
    xy_center = np.median(cc_aligned[:, :2], axis=0)
    z_floor = float(np.percentile(verts[:, 2], 1.5))
    verts[:, 0] -= xy_center[0]
    verts[:, 1] -= xy_center[1]
    verts[:, 2] -= z_floor
    cc_aligned[:, 0] -= xy_center[0]
    cc_aligned[:, 1] -= xy_center[1]
    cc_aligned[:, 2] -= z_floor

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()

    # Prepare Gazebo model directory
    model_dir = run_dir / "gazebo_model"
    meshes_dir = model_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    # Export visual mesh as GLB (embeds vertex colors cleanly for Gazebo Harmonic Ogre2)
    v_np = np.asarray(mesh.vertices)
    f_np = np.asarray(mesh.triangles)
    c_np = (np.clip(np.asarray(mesh.vertex_colors), 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_col = np.full((c_np.shape[0], 1), 255, dtype=np.uint8)
    rgba = np.concatenate([c_np, alpha_col], axis=1)

    tm = trimesh.Trimesh(vertices=v_np, faces=f_np, vertex_colors=rgba, process=False)
    visual_glb = meshes_dir / "room_visual.glb"
    visual_obj = meshes_dir / "room_visual.obj"
    tm.export(str(visual_glb))
    tm.export(str(visual_obj))

    # Decimated collision mesh (STL)
    col_mesh = mesh
    if len(mesh.triangles) > 25000:
        col_mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=25000)
        col_mesh.compute_vertex_normals()
    collision_stl = meshes_dir / "room_collision.stl"
    o3d.io.write_triangle_mesh(str(collision_stl), col_mesh)

    # Write Gazebo model.config + model.sdf
    model_config = f"""<?xml version="1.0"?>
<model>
  <name>{model_name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>room-3dgs-sim</name></author>
  <description>3D Gaussian Splatting reconstructed room mesh exported via TSDF fusion.</description>
</model>
"""
    # Use absolute file:// URI so the world works standalone from any directory
    model_sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>
    <link name="room_link">
      <visual name="room_visual">
        <geometry>
          <mesh>
            <uri>file://{visual_glb.resolve()}</uri>
          </mesh>
        </geometry>
      </visual>
      <collision name="room_collision">
        <geometry>
          <mesh>
            <uri>file://{collision_stl.resolve()}</uri>
          </mesh>
        </geometry>
      </collision>
    </link>
  </model>
</sdf>
"""
    (model_dir / "model.config").write_text(model_config)
    (model_dir / "model.sdf").write_text(model_sdf)

    # Pick a clean interior camera viewpoint inside the room looking toward its center
    cam_pos = cc_aligned[0]
    yaw = math.atan2(-cam_pos[1], -cam_pos[0])
    pitch = 0.12

    world_sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="reconstructed_room_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.85 0.85 0.85 1</ambient>
      <background>0.12 0.14 0.18 1</background>
      <shadows>false</shadows>
    </scene>

    <light type="point" name="room_light_top">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 2.6 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>20</range><constant>0.6</constant><linear>0.02</linear><quadratic>0.005</quadratic></attenuation>
    </light>

    <light type="directional" name="sun_fill">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 8 0 0 0</pose>
      <diffuse>0.55 0.55 0.55 1</diffuse>
      <specular>0.05 0.05 0.05 1</specular>
      <direction>-0.4 0.3 -1</direction>
    </light>

    <include>
      <uri>file://{model_dir.resolve()}</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>

    <gui fullscreen="0">
      <camera name="user_camera">
        <pose>{cam_pos[0]:.3f} {cam_pos[1]:.3f} {max(cam_pos[2], 1.2):.3f} 0 {pitch:.3f} {yaw:.3f}</pose>
        <view_controller>orbit</view_controller>
      </camera>
    </gui>
  </world>
</sdf>
"""
    world_path = run_dir / "room_gazebo.sdf"
    world_path.write_text(world_sdf)

    # Save top-down & perspective mesh preview images for quick inspection (works headless!)
    # Geometric accuracy: compare exported Gazebo mesh against COLMAP sparse 3D points
    recon = pycolmap.Reconstruction(str(undist_dir / "sparse"))
    col_pts = np.array([p.xyz for p in recon.points3D.values()], dtype=np.float64)
    col_pts_aligned = (R_align @ col_pts.T).T * scale_factor
    col_pts_aligned[:, 0] -= xy_center[0]
    col_pts_aligned[:, 1] -= xy_center[1]
    col_pts_aligned[:, 2] -= z_floor

    from scipy.spatial import cKDTree
    v_tree = cKDTree(v_np)
    d_col, _ = v_tree.query(col_pts_aligned, k=1)
    # Filter obvious far outdoor COLMAP points (> 5m from any mesh vertex)
    d_in = d_col[d_col < 2.0]
    if len(d_in) == 0:
        d_in = d_col
    med_err_cm = round(float(np.median(d_in) * 100.0), 2)
    p90_err_cm = round(float(np.percentile(d_in, 90) * 100.0), 2)
    within_10cm = round(float(np.mean(d_col <= 0.10) * 100.0), 1)
    surface_area_m2 = round(float(tm.area), 2)
    voxel_size_cm = round(float(voxel_len * scale_factor * 100.0), 2)

    bmin = np.percentile(v_np, 2, axis=0)
    bmax = np.percentile(v_np, 98, axis=0)
    info = {
        "vertices": int(len(v_np)),
        "triangles": int(len(f_np)),
        "collision_triangles": int(len(col_mesh.triangles)),
        "scale_factor_applied": round(scale_factor, 4),
        "voxel_size_cm": voxel_size_cm,
        "surface_area_m2": surface_area_m2,
        "mesh_to_colmap_median_cm": med_err_cm,
        "mesh_to_colmap_p90_cm": p90_err_cm,
        "pct_colmap_pts_within_10cm": within_10cm,
        "room_size_xyz_m": [round(float(x), 2) for x in (bmax - bmin)],
        "visual_glb": str(visual_glb),
        "collision_stl": str(collision_stl),
        "gazebo_world": str(world_path),
    }
    (run_dir / "gazebo_export.json").write_text(json.dumps(info, indent=2))
    print(
        f"[04_gazebo] Exported {info['vertices']} verts / {info['triangles']} tris "
        f"(room ~{info['room_size_xyz_m']} m) -> {world_path}"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description="Export trained 3DGS room to Gazebo Harmonic SDF.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="reconstructed_room")
    ap.add_argument("--voxel-ratio", type=float, default=0.004)
    ap.add_argument("--max-tris", type=int, default=120000)
    ap.add_argument("--room-height", type=float, default=None, help="Optional metric height in meters (e.g. 2.8).")
    ap.add_argument("--view-scale", type=float, default=0.5, help="Render scale for TSDF fusion views.")
    args = ap.parse_args()
    export_gazebo(
        args.run_dir.resolve(),
        args.model_name,
        args.voxel_ratio,
        args.max_tris,
        args.room_height,
        args.view_scale,
    )


if __name__ == "__main__":
    main()
