"""Extract a hybrid LiDAR+stereo surface mesh and multi-view UV textures for a global PCD map."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import open3d as o3d
import torch
import yaml
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import (  # noqa: E402
    bake_multiview_texture,
    export_textured_mesh,
    scale_intrinsics_array,
)
from tsdf_mesh import (  # noqa: E402
    _SparseTSDFVolume,
    _iter_progress,
    _remove_small_clusters,
    _resolve_torch_device,
    save_tsdf_mesh,
)

# ROS body link (X fwd, Y left, Z up) -> ROS optical frame (X right, Y down, Z fwd).
# p_link = R_LINK_TO_OPTICAL @ p_optical
_R_LINK_TO_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _make_transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """Build a 4x4 rigid transform from translation xyz and Euler rpy ('xyz' intrinsic/extrinsic ROS)."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def _orthonormalize_rotation(R: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(R)
    R_out = U @ Vt
    if np.linalg.det(R_out) < 0:
        U[:, -1] *= -1.0
        R_out = U @ Vt
    return R_out


def parse_urdf_transforms(urdf_path: Path, base_link: str = "base_link") -> dict[str, np.ndarray]:
    """Parse fixed/revolute joint origins from a URDF and return T_base_link for each link."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    parent_of: dict[str, tuple[str, np.ndarray]] = {}
    all_links: set[str] = {el.attrib["name"] for el in root.findall("link") if "name" in el.attrib}

    for joint in root.findall("joint"):
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        if parent_el is None or child_el is None:
            continue
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        origin_el = joint.find("origin")
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        if origin_el is not None:
            if "xyz" in origin_el.attrib:
                xyz = [float(v) for v in origin_el.attrib["xyz"].split()]
            if "rpy" in origin_el.attrib:
                rpy = [float(v) for v in origin_el.attrib["rpy"].split()]
        parent_of[child] = (parent, _make_transform(xyz, rpy))
        all_links.add(parent)
        all_links.add(child)

    resolved: dict[str, np.ndarray] = {base_link: np.eye(4, dtype=np.float64)}

    def _resolve(link: str) -> np.ndarray | None:
        if link in resolved:
            return resolved[link]
        if link not in parent_of:
            return None
        parent, T_parent_child = parent_of[link]
        T_base_parent = _resolve(parent)
        if T_base_parent is None:
            return None
        T_base_child = T_base_parent @ T_parent_child
        resolved[link] = T_base_child
        return T_base_child

    for link in sorted(all_links):
        _resolve(link)

    return resolved


def _sorted_timestamp_images(img_dir: Path) -> tuple[np.ndarray, list[Path]]:
    """Return sorted nanosecond timestamps and file paths from an image directory."""
    exts = {".jpg", ".jpeg", ".png"}
    items: list[tuple[int, Path]] = []
    for p in img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            try:
                ts = int(p.stem)
            except ValueError:
                continue
            items.append((ts, p))
    items.sort(key=lambda x: x[0])
    if not items:
        raise FileNotFoundError(f"No timestamped images found in {img_dir}")
    ts_arr = np.array([it[0] for it in items], dtype=np.int64)
    paths = [it[1] for it in items]
    return ts_arr, paths


def pair_stereo_images(
    left_dir: Path,
    right_dir: Path,
    max_sync_ms: float = 50.0,
    frame_step: int = 1,
    max_frames: int = -1,
) -> tuple[np.ndarray, list[Path], list[Path]]:
    """Synchronize left and right camera image paths by nearest timestamp within max_sync_ms."""
    ts_l, paths_l = _sorted_timestamp_images(left_dir)
    ts_r, paths_r = _sorted_timestamp_images(right_dir)

    max_diff_ns = int(max_sync_ms * 1e6)
    paired_ts: list[int] = []
    paired_l: list[Path] = []
    paired_r: list[Path] = []

    idx_r = np.searchsorted(ts_r, ts_l)
    for i, t_l in enumerate(ts_l):
        best_j = -1
        best_diff = max_diff_ns + 1
        for cand in (int(idx_r[i]) - 1, int(idx_r[i])):
            if 0 <= cand < len(ts_r):
                diff = abs(int(ts_r[cand]) - int(t_l))
                if diff < best_diff:
                    best_diff = diff
                    best_j = cand
        if best_j >= 0 and best_diff <= max_diff_ns:
            paired_ts.append(int(t_l))
            paired_l.append(paths_l[i])
            paired_r.append(paths_r[best_j])

    if not paired_ts:
        raise RuntimeError(
            f"No left/right image pairs matched within {max_sync_ms:.1f} ms between {left_dir} and {right_dir}."
        )

    step = max(1, int(frame_step))
    paired_ts = paired_ts[::step]
    paired_l = paired_l[::step]
    paired_r = paired_r[::step]

    if max_frames is not None and max_frames > 0:
        paired_ts = paired_ts[:max_frames]
        paired_l = paired_l[:max_frames]
        paired_r = paired_r[:max_frames]

    return np.array(paired_ts, dtype=np.int64), paired_l, paired_r


def load_camera_intrinsics(
    side_dir: Path,
    actual_hw: tuple[int, int],
    info_yaml: Path | None = None,
    npz_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (3, 3) intrinsics K and distortion D for a camera, preferring full-res camera_info.yaml."""
    h_act, w_act = int(actual_hw[0]), int(actual_hw[1])

    yaml_cand = info_yaml or (side_dir / "zed_lean_camera_node" / "rgb" / "camera_info.yaml")
    if yaml_cand.is_file():
        with open(yaml_cand, "r", encoding="utf-8") as f:
            info = yaml.safe_load(f)
        K = np.asarray(info["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
        D = np.asarray(info.get("distortion_coefficients", {}).get("data", []), dtype=np.float64)
        w_yaml = int(info.get("image_width", w_act))
        h_yaml = int(info.get("image_height", h_act))
        if (h_yaml, w_yaml) != (h_act, w_act):
            K = scale_intrinsics_array(K[None], (h_yaml, w_yaml), (h_act, w_act))[0]
        return K, D

    npz_cand = npz_path or (side_dir / "camera_intrinsics.npz")
    if npz_cand.is_file():
        data = np.load(npz_cand, allow_pickle=True)
        K = np.asarray(data["intrinsics"][0], dtype=np.float64).reshape(3, 3)
        D = np.asarray(data["distortion"], dtype=np.float64) if "distortion" in data else np.zeros(5)
        if "image_size" in data:
            h_npz, w_npz = int(data["image_size"][0]), int(data["image_size"][1])
        else:
            # Infer preprocessing canvas size from principal point when image_size is absent.
            w_npz = max(1, int(round(2.0 * K[0, 2])))
            h_npz = max(1, int(round(2.0 * K[1, 2])))
        if (h_npz, w_npz) != (h_act, w_act):
            K = scale_intrinsics_array(K[None], (h_npz, w_npz), (h_act, w_act))[0]
        return K, D

    npy_dir = side_dir / "camera_intrinsics"
    if (npy_dir / "intrinsics.npy").is_file():
        K = np.asarray(np.load(npy_dir / "intrinsics.npy")[0], dtype=np.float64).reshape(3, 3)
        D = (
            np.asarray(np.load(npy_dir / "distortion.npy"), dtype=np.float64)
            if (npy_dir / "distortion.npy").is_file()
            else np.zeros(5)
        )
        w_npy = max(1, int(round(2.0 * K[0, 2])))
        h_npy = max(1, int(round(2.0 * K[1, 2])))
        if (h_npy, w_npy) != (h_act, w_act):
            K = scale_intrinsics_array(K[None], (h_npy, w_npy), (h_act, w_act))[0]
        return K, D

    raise FileNotFoundError(
        f"Neither camera_info.yaml, camera_intrinsics.npz, nor camera_intrinsics/ found under {side_dir}"
    )


def load_imu_gyro(imu_csv: Path, t_min_ns: int, t_max_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Load IMU timestamps (ns) and angular velocities (rad/s) within the requested time window."""
    if not imu_csv.is_file():
        return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)

    lo = t_min_ns - 2_000_000_000
    hi = t_max_ns + 2_000_000_000
    ts_list: list[int] = []
    gyro_list: list[list[float]] = []

    with open(imu_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row["stamp_ns"])
            if ts < lo:
                continue
            if ts > hi:
                break
            ts_list.append(ts)
            gyro_list.append(
                [
                    float(row["angular_velocity_x"]),
                    float(row["angular_velocity_y"]),
                    float(row["angular_velocity_z"]),
                ]
            )
    if not ts_list:
        return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)
    return np.array(ts_list, dtype=np.int64), np.array(gyro_list, dtype=np.float64)


def load_gps_enu(gps_csv: Path, t_min_ns: int, t_max_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Load GPS timestamps (ns) and local ENU positions (meters) relative to the first sample."""
    if not gps_csv.is_file():
        return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)

    lo = t_min_ns - 2_000_000_000
    hi = t_max_ns + 2_000_000_000
    ts_list: list[int] = []
    lla_list: list[list[float]] = []

    with open(gps_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row["stamp_ns"])
            if ts < lo:
                continue
            if ts > hi:
                break
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            alt = float(row["altitude"])
            if math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt):
                ts_list.append(ts)
                lla_list.append([lat, lon, alt])

    if not ts_list:
        return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)

    lla = np.array(lla_list, dtype=np.float64)
    lat0, lon0, alt0 = lla[0]
    r_earth = 6378137.0
    north = np.radians(lla[:, 0] - lat0) * r_earth
    east = np.radians(lla[:, 1] - lon0) * r_earth * math.cos(math.radians(lat0))
    up = lla[:, 2] - alt0
    return np.array(ts_list, dtype=np.int64), np.stack([east, north, up], axis=1)


def _crop_map_cloud(
    map_pts: np.ndarray,
    map_norms: np.ndarray,
    center_xyz: np.ndarray,
    radius: float,
) -> o3d.geometry.PointCloud:
    d2 = np.sum((map_pts - center_xyz[None, :]) ** 2, axis=1)
    mask = d2 <= (radius * radius)
    sub = o3d.geometry.PointCloud()
    sub.points = o3d.utility.Vector3dVector(map_pts[mask])
    sub.normals = o3d.utility.Vector3dVector(map_norms[mask])
    return sub


def localize_trajectory(
    gmap_ds: o3d.geometry.PointCloud,
    livox_dir: Path,
    T_base_livox: np.ndarray,
    T_base_imu: np.ndarray,
    timestamps_ns: np.ndarray,
    imu_ts: np.ndarray,
    imu_gyro: np.ndarray,
    crop_radius: float = 55.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track 6-DoF T_map_base poses at each camera timestamp via IMU prediction + LiDAR ICP."""
    scans = sorted(livox_dir.glob("*.pcd"))
    if not scans:
        raise FileNotFoundError(f"No LiDAR .pcd scans found in {livox_dir}")
    scan_ts = np.array([int(p.stem) for p in scans], dtype=np.int64)

    gpts = np.asarray(gmap_ds.points)
    gnorms = np.asarray(gmap_ds.normals)
    R_bl = T_base_livox[:3, :3]
    t_bl = T_base_livox[:3, 3]
    R_bi = T_base_imu[:3, :3]

    def _load_local_scan(t_ns: int) -> o3d.geometry.PointCloud:
        si = int(np.searchsorted(scan_ts, t_ns))
        si = min(max(si, 0), len(scans) - 1)
        if si > 0 and abs(int(scan_ts[si - 1]) - t_ns) < abs(int(scan_ts[si]) - t_ns):
            si -= 1
        pts_list = []
        for k in range(max(0, si - 1), min(len(scans), si + 2)):
            sc = o3d.io.read_point_cloud(str(scans[k]))
            pts_list.append(np.asarray(sc.points))
        pts_l = np.vstack(pts_list)
        pts_b = (pts_l @ R_bl.T) + t_bl
        pcd_b = o3d.geometry.PointCloud()
        pcd_b.points = o3d.utility.Vector3dVector(pts_b)
        return pcd_b.voxel_down_sample(0.15)

    n = len(timestamps_ns)
    T_poses = np.empty((n, 4, 4), dtype=np.float64)
    fitnesses = np.empty((n,), dtype=np.float64)
    rmses = np.empty((n,), dtype=np.float64)

    # Initial frame localization: try identity first, fall back to 360-deg yaw search if needed.
    sc0 = _load_local_scan(int(timestamps_ns[0]))
    local0 = _crop_map_cloud(gpts, gnorms, np.zeros(3), crop_radius)
    reg0 = o3d.pipelines.registration.registration_icp(
        sc0,
        local0,
        2.0,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    T_init0 = np.array(reg0.transformation, copy=True)
    if reg0.fitness < 0.70:
        best_fit = reg0.fitness
        for yaw_deg in range(0, 360, 15):
            T_cand = np.eye(4)
            T_cand[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
            r_try = o3d.pipelines.registration.registration_icp(
                sc0,
                local0,
                2.0,
                T_cand,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
            )
            if r_try.fitness > best_fit:
                best_fit = r_try.fitness
                T_init0 = np.array(r_try.transformation, copy=True)

    reg0_fine = o3d.pipelines.registration.registration_icp(
        sc0,
        local0,
        0.4,
        T_init0,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    T_cur = np.array(reg0_fine.transformation, copy=True)
    T_poses[0] = T_cur
    fitnesses[0] = reg0_fine.fitness
    rmses[0] = reg0_fine.inlier_rmse

    def _step_icp(
        T_cur_in: np.ndarray,
        vel_in: np.ndarray,
        t_prev_ns: int,
        t_next_ns: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        dt = (t_next_ns - t_prev_ns) * 1e-9
        T_pred = T_cur_in.copy()
        if dt > 0.0:
            if len(imu_ts) > 0:
                i0 = int(np.searchsorted(imu_ts, t_prev_ns, side="left"))
                i1 = int(np.searchsorted(imu_ts, t_next_ns, side="right"))
                if i1 > i0:
                    w_base = R_bi @ imu_gyro[i0:i1].mean(axis=0)
                    T_pred[:3, :3] = T_pred[:3, :3] @ Rotation.from_rotvec(w_base * dt).as_matrix()
            T_pred[:3, 3] = T_pred[:3, 3] + vel_in * dt

        sc_b = _load_local_scan(t_next_ns)
        local_map = _crop_map_cloud(gpts, gnorms, T_pred[:3, 3], crop_radius)

        reg1 = o3d.pipelines.registration.registration_icp(
            sc_b,
            local_map,
            2.0,
            T_pred,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        if reg1.fitness < 0.45:
            reg1 = o3d.pipelines.registration.registration_icp(
                sc_b,
                local_map,
                5.0,
                T_pred,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=35),
            )
        reg2 = o3d.pipelines.registration.registration_icp(
            sc_b,
            local_map,
            0.4,
            reg1.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        T_new = np.array(reg2.transformation, copy=True)
        vel_out = (T_new[:3, 3] - T_cur_in[:3, 3]) / dt if dt > 1e-3 else vel_in
        return T_new, vel_out, float(reg2.fitness), float(reg2.inlier_rmse)

    vel = np.zeros(3, dtype=np.float64)
    prev_t = int(timestamps_ns[0])
    max_step_ns = 1_200_000_000  # Sub-step every ~1s when frame_step is large so ICP never loses lock.

    for k in _iter_progress(range(1, n), desc="Localizing LiDAR poses", total=max(n - 1, 1)):
        t_now = int(timestamps_ns[k])
        while t_now - prev_t > max_step_ns:
            t_mid = prev_t + 1_000_000_000
            T_cur, vel, _, _ = _step_icp(T_cur, vel, prev_t, t_mid)
            prev_t = t_mid

        T_cur, vel, fit_k, rmse_k = _step_icp(T_cur, vel, prev_t, t_now)
        prev_t = t_now
        T_poses[k] = T_cur
        fitnesses[k] = fit_k
        rmses[k] = rmse_k

    return T_poses, fitnesses, rmses


def project_urdf_ego_mask(
    T_bc: np.ndarray,
    K: np.ndarray,
    out_hw: tuple[int, int],
    chassis_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.25, 0.62),
        (-0.58, 0.58),
        (-0.12, 0.24),
    ),
) -> np.ndarray:
    """Project the 3D rover chassis/wheels bounding volume from base_link into camera image space."""
    h_out, w_out = int(out_hw[0]), int(out_hw[1])
    (x0, x1), (y0, y1), (z0, z1) = chassis_bounds

    xs = np.linspace(x0, x1, 60)
    ys = np.linspace(y0, y1, 60)
    zs = np.linspace(z0, z1, 24)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    # Central battery/gearbox/electronics stack sits slightly higher in the middle.
    bx, by, bz = np.meshgrid(
        np.linspace(-0.28, 0.35, 36),
        np.linspace(-0.28, 0.28, 32),
        np.linspace(0.0, 0.30, 18),
        indexing="ij",
    )
    pts = np.vstack([pts, np.stack([bx, by, bz], axis=-1).reshape(-1, 3)])

    T_cb = np.linalg.inv(T_bc)
    p_c = (pts @ T_cb[:3, :3].T) + T_cb[:3, 3]
    p_c = p_c[p_c[:, 2] > 0.15]
    if len(p_c) == 0:
        return np.zeros((h_out, w_out), dtype=bool)

    u = np.round(K[0, 0] * (p_c[:, 0] / p_c[:, 2]) + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * (p_c[:, 1] / p_c[:, 2]) + K[1, 2]).astype(np.int32)
    inb = (u >= 0) & (u < w_out) & (v >= 0) & (v < h_out)

    mask = np.zeros((h_out, w_out), dtype=np.uint8)
    mask[v[inb], u[inb]] = 255
    k_close = max(15, (min(h_out, w_out) // 32) | 1)
    k_dil = max(11, (min(h_out, w_out) // 48) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), dtype=np.uint8))
    mask = cv2.dilate(mask, np.ones((k_dil, k_dil), dtype=np.uint8))
    return mask > 0


def load_cart_mask(
    img_path: Path,
    mask_dir: Path | None,
    out_hw: tuple[int, int],
    fallback_mask: np.ndarray,
) -> np.ndarray:
    """Load per-frame cart-body mask (True = cart body to exclude) or return fallback_mask."""
    h_out, w_out = int(out_hw[0]), int(out_hw[1])
    if mask_dir is not None and mask_dir.is_dir():
        cand = mask_dir / img_path.name
        if not cand.is_file():
            for ext in (".png", ".jpg", ".jpeg"):
                alt = mask_dir / f"{img_path.stem}{ext}"
                if alt.is_file():
                    cand = alt
                    break
        if cand.is_file():
            m = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                if m.shape[:2] != (h_out, w_out):
                    m = cv2.resize(m, (w_out, h_out), interpolation=cv2.INTER_NEAREST)
                # Slightly dilate cart mask by 5px to eliminate edge halo bleed on boundaries.
                k = max(3, (min(h_out, w_out) // 240) | 1)
                m = cv2.dilate((m > 127).astype(np.uint8), np.ones((k, k), dtype=np.uint8))
                return m > 0
    return fallback_mask


def _solve_hand_eye_rotation(
    image_paths: Sequence[Path],
    motion_pairs: Sequence[tuple[int, int]],
    T_map_base: np.ndarray,
    K: np.ndarray,
    ego_mask_full: np.ndarray,
    fallback_R_bc: np.ndarray,
) -> np.ndarray:
    """Solve R_base_cam using rotation axes and translation directions via 2-pass Wahba SVD."""
    sift = cv2.SIFT_create(1600)
    bf = cv2.BFMatcher()
    feat_mask = (~ego_mask_full).astype(np.uint8) * 255

    needed_indices = sorted({idx for pair in motion_pairs for idx in pair})
    feats: dict[int, tuple] = {}
    for idx in needed_indices:
        im = cv2.imread(str(image_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            feats[idx] = sift.detectAndCompute(im, feat_mask)

    v_b_list: list[np.ndarray] = []
    v_c_list: list[np.ndarray] = []
    for i, j in motion_pairs:
        if i not in feats or j not in feats:
            continue
        T_b_ij = np.linalg.inv(T_map_base[i]) @ T_map_base[j]
        t_b = T_b_ij[:3, 3]
        dist_b = float(np.linalg.norm(t_b))
        rot_vec_b = Rotation.from_matrix(T_b_ij[:3, :3]).as_rotvec()
        ang_b = float(np.linalg.norm(rot_vec_b))
        if dist_b < 0.8 and ang_b < math.radians(2.0):
            continue

        kp1, des1 = feats[i]
        kp2, des2 = feats[j]
        if des1 is None or des2 is None or len(kp1) < 30 or len(kp2) < 30:
            continue
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.7 * n.distance]
        if len(good) < 35:
            continue

        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        try:
            E, msk = cv2.findEssentialMat(
                p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0
            )
            if E is None or msk is None or E.shape != (3, 3):
                continue
            _, R_21, t_21, msk_p = cv2.recoverPose(E, p1, p2, K, mask=msk)
        except cv2.error:
            continue

        if int(msk_p.sum()) < 25:
            continue

        R_c_ij = R_21.T
        t_c = -(R_21.T @ t_21).ravel()
        rot_vec_c = Rotation.from_matrix(R_c_ij).as_rotvec()
        ang_c = float(np.linalg.norm(rot_vec_c))
        if abs(ang_b - ang_c) > math.radians(2.5):
            continue

        if ang_b >= math.radians(2.0) and ang_c > 1e-6:
            v_b_list.append(rot_vec_b / ang_b)
            v_c_list.append(rot_vec_c / ang_c)
        if dist_b >= 1.0 and np.linalg.norm(t_c) > 1e-6:
            v_b_list.append(t_b / dist_b)
            v_c_list.append(t_c / np.linalg.norm(t_c))

    if len(v_b_list) < 6:
        print(
            f"[Warn] Only {len(v_b_list)} Hand-Eye motion vectors found; "
            "falling back to URDF nominal camera orientation."
        )
        return fallback_R_bc

    vb = np.asarray(v_b_list, dtype=np.float64)
    vc = np.asarray(v_c_list, dtype=np.float64)
    R_bc = _orthonormalize_rotation(vb.T @ vc)
    errs = np.degrees(np.arccos(np.clip(np.sum(vb * (vc @ R_bc.T), axis=1), -1.0, 1.0)))
    inl = errs < 5.0
    if int(inl.sum()) >= 6:
        R_bc = _orthonormalize_rotation(vb[inl].T @ vc[inl])
    return R_bc


def _estimate_stereo_relative_pose(
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    sample_indices: Sequence[int],
    K_l: np.ndarray,
    D_l: np.ndarray,
    K_r: np.ndarray,
    D_r: np.ndarray,
    ego_mask_l: np.ndarray,
    ego_mask_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate left->right relative rotation R_rl and unit translation t_rl across stereo pairs."""
    sift = cv2.SIFT_create(2000)
    bf = cv2.BFMatcher()
    mask_l_u8 = (~ego_mask_l).astype(np.uint8) * 255
    mask_r_u8 = (~ego_mask_r).astype(np.uint8) * 255

    R_samples: list[np.ndarray] = []
    t_samples: list[np.ndarray] = []
    d_l = D_l if len(D_l) in (4, 5, 8, 12, 14) else None
    d_r = D_r if len(D_r) in (4, 5, 8, 12, 14) else None

    for idx in sample_indices[:15]:
        im_l = cv2.imread(str(left_paths[idx]), cv2.IMREAD_GRAYSCALE)
        im_r = cv2.imread(str(right_paths[idx]), cv2.IMREAD_GRAYSCALE)
        kp1, des1 = sift.detectAndCompute(im_l, mask_l_u8)
        kp2, des2 = sift.detectAndCompute(im_r, mask_r_u8)
        if des1 is None or des2 is None or len(kp1) < 30 or len(kp2) < 30:
            continue
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.7 * n.distance]
        if len(good) < 40:
            continue

        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        p1_n = cv2.undistortPoints(p1.reshape(-1, 1, 2), K_l, d_l).reshape(-1, 2)
        p2_n = cv2.undistortPoints(p2.reshape(-1, 1, 2), K_r, d_r).reshape(-1, 2)

        try:
            E, msk = cv2.findEssentialMat(
                p1_n, p2_n, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=0.002
            )
            if E is None or msk is None or E.shape != (3, 3):
                continue
            _, R_rl, t_rl, msk_p = cv2.recoverPose(E, p1_n, p2_n, np.eye(3), mask=msk)
        except cv2.error:
            continue

        if int(msk_p.sum()) < 30:
            continue
        # Right camera must sit to the right of left camera (t_rl[0] < 0 since p_r = R_rl p_l + t_rl).
        if float(t_rl[0, 0]) > -0.3:
            continue
        R_samples.append(R_rl)
        t_samples.append(t_rl.ravel())

    if not R_samples:
        raise RuntimeError("Failed to estimate left-to-right stereo relative pose from SIFT.")

    R_mean = _orthonormalize_rotation(np.sum(R_samples, axis=0))
    t_mean = np.mean(t_samples, axis=0)
    t_mean /= np.linalg.norm(t_mean)
    return R_mean, t_mean


def _estimate_stereo_baseline(
    gmap_pts: np.ndarray,
    T_map_base: np.ndarray,
    R_bc_l: np.ndarray,
    t_bc_nom: np.ndarray,
    R_rl: np.ndarray,
    t_rl_unit: np.ndarray,
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    sample_indices: Sequence[int],
    K_l: np.ndarray,
    D_l: np.ndarray,
    K_r: np.ndarray,
    D_r: np.ndarray,
    ego_mask_l: np.ndarray,
    ego_mask_r: np.ndarray,
) -> float:
    """Recover metric stereo baseline (meters) by scaling triangulated features to GlobalMap.pcd."""
    sift = cv2.SIFT_create(2500)
    bf = cv2.BFMatcher()
    mask_l_u8 = (~ego_mask_l).astype(np.uint8) * 255
    mask_r_u8 = (~ego_mask_r).astype(np.uint8) * 255
    d_l = D_l if len(D_l) in (4, 5, 8, 12, 14) else None
    d_r = D_r if len(D_r) in (4, 5, 8, 12, 14) else None

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R_rl, t_rl_unit.reshape(3, 1)])
    ratios: list[float] = []

    for idx in sample_indices[:10]:
        im_l = cv2.imread(str(left_paths[idx]), cv2.IMREAD_GRAYSCALE)
        im_r = cv2.imread(str(right_paths[idx]), cv2.IMREAD_GRAYSCALE)
        kp1, des1 = sift.detectAndCompute(im_l, mask_l_u8)
        kp2, des2 = sift.detectAndCompute(im_r, mask_r_u8)
        if des1 is None or des2 is None:
            continue
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.7 * n.distance]
        if len(good) < 40:
            continue

        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        p1_n = cv2.undistortPoints(p1.reshape(-1, 1, 2), K_l, d_l).reshape(-1, 2)
        p2_n = cv2.undistortPoints(p2.reshape(-1, 1, 2), K_r, d_r).reshape(-1, 2)

        pts4d = cv2.triangulatePoints(P1, P2, p1_n.T, p2_n.T)
        valid_tri = np.abs(pts4d[3]) > 1e-6
        pts3d = (pts4d[:3, valid_tri] / pts4d[3, valid_tri]).T
        p1_v = p1[valid_tri]

        # Project nearby GlobalMap points into left camera frame.
        T_mb = T_map_base[idx]
        m_crop = np.sum((gmap_pts - T_mb[:3, 3]) ** 2, axis=1) < 50.0 ** 2
        p_b = (gmap_pts[m_crop] - T_mb[:3, 3]) @ T_mb[:3, :3]
        p_c = (p_b - t_bc_nom) @ R_bc_l
        p_c = p_c[(p_c[:, 2] > 1.5) & (p_c[:, 2] < 45.0)]
        u_lid = K_l[0, 0] * p_c[:, 0] / p_c[:, 2] + K_l[0, 2]
        v_lid = K_l[1, 1] * p_c[:, 1] / p_c[:, 2] + K_l[1, 2]

        for (uu, vv), pt_unit in zip(p1_v, pts3d):
            z_unit = float(pt_unit[2])
            if z_unit <= 0.1:
                continue
            near = (np.abs(u_lid - uu) < 10.0) & (np.abs(v_lid - vv) < 10.0)
            if int(near.sum()) >= 3:
                z_lid = float(np.percentile(p_c[near, 2], 25))
                if 2.0 < z_lid < 20.0:
                    ratio = z_lid / z_unit
                    if 0.10 < ratio < 0.70:
                        ratios.append(ratio)

    if len(ratios) < 15:
        print(f"[Warn] Only {len(ratios)} near-field baseline matches; using fallback 0.38 m.")
        return 0.38
    return float(np.median(ratios))


def calibrate_camera_extrinsics(
    gmap_pts: np.ndarray,
    T_map_base: np.ndarray,
    T_base_cam_urdf: np.ndarray,
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    K_l: np.ndarray,
    D_l: np.ndarray,
    K_r: np.ndarray,
    D_r: np.ndarray,
    ego_mask_l_full: np.ndarray,
    ego_mask_r_full: np.ndarray,
    stereo_baseline_override: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract 6-DoF T_base_cam_left, T_base_cam_right, and stereo (R_rl, t_rl) from URDF + motion."""
    # Build contiguous short-baseline motion pairs (~1.5-5 m apart) across evenly distributed & turning anchors.
    n = len(left_paths)
    active = [0]
    for i in range(1, n):
        d_pos = float(np.linalg.norm(T_map_base[i, :3, 3] - T_map_base[active[-1], :3, 3]))
        d_rot = float(
            np.linalg.norm(
                Rotation.from_matrix(
                    T_map_base[active[-1], :3, :3].T @ T_map_base[i, :3, :3]
                ).as_rotvec()
            )
        )
        if d_pos >= 1.5 or d_rot >= math.radians(3.0):
            active.append(i)

    if len(active) < 4:
        active = list(range(0, n))

    # Score anchors in `active` by local rotation so turns are well represented alongside straight driving.
    turn_scores = []
    for a in range(len(active) - 1):
        i0, i1 = active[a], active[a + 1]
        ang = float(
            np.linalg.norm(
                Rotation.from_matrix(T_map_base[i0, :3, :3].T @ T_map_base[i1, :3, :3]).as_rotvec()
            )
        )
        turn_scores.append((ang, a))
    turn_scores.sort(reverse=True)

    anchors: set[int] = set(np.linspace(0, max(len(active) - 2, 0), min(18, max(len(active) - 1, 1)), dtype=int).tolist())
    for _ang, a in turn_scores[:16]:
        anchors.add(a)

    motion_pairs: list[tuple[int, int]] = []
    for a in sorted(anchors):
        for step in (1, 2):
            if a + step < len(active):
                i, j = active[a], active[a + step]
                if float(np.linalg.norm(T_map_base[j, :3, 3] - T_map_base[i, :3, 3])) <= 6.5:
                    motion_pairs.append((i, j))

    sample_indices = sorted({idx for pair in motion_pairs for idx in pair})
    stereo_indices = list(np.linspace(0, n - 1, min(n, 25), dtype=int))

    fallback_R_bc = T_base_cam_urdf[:3, :3] @ _R_LINK_TO_OPTICAL
    print(
        f"Calibrating 6-DoF camera extrinsics across {len(motion_pairs)} local motion pairs "
        f"({len(sample_indices)} frames)..."
    )
    R_bc_l_raw = _solve_hand_eye_rotation(
        left_paths, motion_pairs, T_map_base, K_l, ego_mask_l_full, fallback_R_bc
    )
    R_bc_r_raw = _solve_hand_eye_rotation(
        right_paths, motion_pairs, T_map_base, K_r, ego_mask_r_full, fallback_R_bc
    )
    R_rl, t_rl_unit = _estimate_stereo_relative_pose(
        left_paths,
        right_paths,
        stereo_indices,
        K_l,
        D_l,
        K_r,
        D_r,
        ego_mask_l_full,
        ego_mask_r_full,
    )

    # Enforce exact stereo consistency: R_bc_r = R_bc_l @ R_rl^T.
    R_bc_l = _orthonormalize_rotation(0.5 * (R_bc_l_raw + (R_bc_r_raw @ R_rl)))
    R_bc_r = R_bc_l @ R_rl.T

    t_nom = T_base_cam_urdf[:3, 3].copy()
    if stereo_baseline_override > 0:
        baseline = float(stereo_baseline_override)
    else:
        baseline = _estimate_stereo_baseline(
            gmap_pts=gmap_pts,
            T_map_base=T_map_base,
            R_bc_l=R_bc_l,
            t_bc_nom=t_nom,
            R_rl=R_rl,
            t_rl_unit=t_rl_unit,
            left_paths=left_paths,
            right_paths=right_paths,
            sample_indices=stereo_indices,
            K_l=K_l,
            D_l=D_l,
            K_r=K_r,
            D_r=D_r,
            ego_mask_l=ego_mask_l_full,
            ego_mask_r=ego_mask_r_full,
        )

    # Center left and right cameras symmetrically around URDF zedxone_camera_link origin.
    t_lr_in_base = R_bc_l @ (-t_rl_unit * baseline)
    t_bc_l = t_nom - 0.5 * t_lr_in_base
    t_bc_r = t_nom + 0.5 * t_lr_in_base

    T_bc_l = np.eye(4, dtype=np.float64)
    T_bc_l[:3, :3] = R_bc_l
    T_bc_l[:3, 3] = t_bc_l

    T_bc_r = np.eye(4, dtype=np.float64)
    T_bc_r[:3, :3] = R_bc_r
    T_bc_r[:3, 3] = t_bc_r

    eul_l = Rotation.from_matrix(R_bc_l @ _R_LINK_TO_OPTICAL.T).as_euler("xyz", degrees=True)
    eul_r = Rotation.from_matrix(R_bc_r @ _R_LINK_TO_OPTICAL.T).as_euler("xyz", degrees=True)
    eul_rl = Rotation.from_matrix(R_rl).as_euler("xyz", degrees=True)
    print(f"Calibrated Left  mount rpy (deg): {np.round(eul_l, 2)}, xyz: {np.round(t_bc_l, 3)}")
    print(f"Calibrated Right mount rpy (deg): {np.round(eul_r, 2)}, xyz: {np.round(t_bc_r, 3)}")
    print(f"Stereo R_rl (deg): {np.round(eul_rl, 2)}, recovered baseline: {baseline:.3f} m")

    return T_bc_l, T_bc_r, R_rl, t_rl_unit * baseline, baseline


def render_lidar_depth(
    gmap_pts: np.ndarray,
    T_cam_map: np.ndarray,
    K: np.ndarray,
    hw: tuple[int, int],
    depth_trunc: float,
) -> np.ndarray:
    """Project GlobalMap.pcd into a continuous z-buffered depth map with range-adaptive splatting."""
    h, w = int(hw[0]), int(hw[1])
    R_cm = T_cam_map[:3, :3]
    t_cm = T_cam_map[:3, 3]
    cam_pos = -(R_cm.T @ t_cm)

    r_max = depth_trunc + 4.0
    d2 = np.sum((gmap_pts - cam_pos[None, :]) ** 2, axis=1)
    pts = gmap_pts[d2 <= r_max * r_max]
    if len(pts) == 0:
        return np.zeros((h, w), dtype=np.float32)

    p_cam = (pts @ R_cm.T) + t_cm[None, :]
    z = p_cam[:, 2]
    val = (z > 0.5) & (z <= depth_trunc)
    if not val.any():
        return np.zeros((h, w), dtype=np.float32)
    p_cam = p_cam[val]
    z = p_cam[:, 2]

    u = np.round(K[0, 0] * (p_cam[:, 0] / z) + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * (p_cam[:, 1] / z) + K[1, 2]).astype(np.int32)
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not inb.any():
        return np.zeros((h, w), dtype=np.float32)
    u, v, z = u[inb], v[inb], z[inb].astype(np.float32)

    dmap = np.full((h, w), 1e6, dtype=np.float32)
    order = np.argsort(-z)
    dmap[v[order], u[order]] = z[order]

    # Range-adaptive min-splat bridges LiDAR point spacing on near road without bleeding far edges.
    d_far = cv2.erode(dmap, np.ones((3, 3), dtype=np.uint8))
    d_mid = cv2.erode(dmap, np.ones((9, 9), dtype=np.uint8))
    d_near = cv2.erode(dmap, np.ones((17, 17), dtype=np.uint8))

    out = np.where(d_far < 1e5, d_far, 0.0).astype(np.float32)
    fill_mid = (out <= 0.0) & (d_mid < 11.0)
    out[fill_mid] = d_mid[fill_mid]
    fill_near = (out <= 0.0) & (d_near < 5.5)
    out[fill_near] = d_near[fill_near]

    # Light depth-aware smoothing only across consistent neighbors so road surfaces are flat.
    valid = out > 0.0
    if valid.any():
        d_blur = cv2.medianBlur(out, 5)
        smooth_mask = valid & (d_blur > 0.0) & (np.abs(d_blur - out) <= np.maximum(0.20, 0.08 * out))
        out[smooth_mask] = 0.5 * out[smooth_mask] + 0.5 * d_blur[smooth_mask]
    return out


class StereoDepthEstimator:
    """Computes metric stereo depth maps in the unrectified left camera frame."""

    def __init__(
        self,
        K_l: np.ndarray,
        D_l: np.ndarray,
        K_r: np.ndarray,
        D_r: np.ndarray,
        R_rl: np.ndarray,
        t_rl: np.ndarray,
        work_hw: tuple[int, int],
    ) -> None:
        self.h, self.w = int(work_hw[0]), int(work_hw[1])
        d_l = D_l if len(D_l) in (4, 5, 8, 12, 14) else np.zeros(5)
        d_r = D_r if len(D_r) in (4, 5, 8, 12, 14) else np.zeros(5)

        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K_l,
            d_l,
            K_r,
            d_r,
            (self.w, self.h),
            R_rl,
            t_rl.reshape(3, 1),
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0.0,
        )
        self.R1 = R1
        self.f_rect = float(P1[0, 0])
        self.baseline = float(np.linalg.norm(t_rl))
        self.map_l1, self.map_l2 = cv2.initUndistortRectifyMap(
            K_l, d_l, R1, P1, (self.w, self.h), cv2.CV_32FC1
        )
        self.map_r1, self.map_r2 = cv2.initUndistortRectifyMap(
            K_r, d_r, R2, P2, (self.w, self.h), cv2.CV_32FC1
        )
        # Inverse remap from rectified pixels back to unrectified left pixels via K_l @ R1^T @ K_rect^-1.
        K_rect = P1[:3, :3]
        H_rect_to_orig = K_l @ R1.T @ np.linalg.inv(K_rect)
        self.H_rect_to_orig = H_rect_to_orig.astype(np.float32)

        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=128,
            blockSize=5,
            P1=8 * 3 * 25,
            P2=32 * 3 * 25,
            disp12MaxDiff=2,
            uniquenessRatio=10,
            speckleWindowSize=120,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def estimate_left_depth(
        self,
        rgb_l: np.ndarray,
        rgb_r: np.ndarray,
        depth_trunc: float,
    ) -> np.ndarray:
        """Compute metric stereo depth aligned to the unrectified left camera frame."""
        rect_l = cv2.remap(rgb_l, self.map_l1, self.map_l2, cv2.INTER_LINEAR)
        rect_r = cv2.remap(rgb_r, self.map_r1, self.map_r2, cv2.INTER_LINEAR)
        disp = self.sgbm.compute(rect_l, rect_r).astype(np.float32) / 16.0

        valid = disp > 1.0
        z_rect = np.zeros_like(disp, dtype=np.float32)
        z_rect[valid] = (self.f_rect * self.baseline) / disp[valid]
        z_rect[(z_rect <= 0.5) | (z_rect > depth_trunc)] = 0.0

        # Warp rectified depth back into the original left camera view.
        z_orig = cv2.warpPerspective(
            z_rect,
            self.H_rect_to_orig,
            (self.w, self.h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return z_orig


def merge_hybrid_depth(
    d_lidar: np.ndarray,
    d_stereo: np.ndarray,
    ego_mask: np.ndarray,
    depth_trunc: float,
) -> np.ndarray:
    """Combine LiDAR depth with stereo depth in near-field/gaps and mask out static rover ego pixels."""
    out = d_lidar.copy()
    has_l = (d_lidar > 0.0) & (d_lidar <= depth_trunc)
    has_s = (d_stereo > 0.5) & (d_stereo <= min(depth_trunc, 20.0))

    # Refine near-field pixels where LiDAR and stereo agree closely.
    agree = has_l & has_s & (np.abs(d_stereo - d_lidar) <= np.maximum(0.4, 0.15 * d_lidar))
    out[agree] = 0.75 * d_lidar[agree] + 0.25 * d_stereo[agree]

    # Fill missing LiDAR pixels using local LiDAR-consistent stereo (or close near-field < 10m).
    d_med = cv2.medianBlur(np.where(has_l, d_lidar, 0.0).astype(np.float32), 5)
    near_consistent = (d_med > 0.0) & (np.abs(d_stereo - d_med) <= np.maximum(0.8, 0.30 * d_med))
    fill = (~has_l) & has_s & (near_consistent | (d_stereo < 10.0))
    out[fill] = d_stereo[fill]

    out[ego_mask] = 0.0
    return out


def _save_calib_overlay(
    out_path: Path,
    img_path: Path,
    gmap_pts: np.ndarray,
    T_cam_map: np.ndarray,
    K: np.ndarray,
) -> None:
    """Write a diagnostic image projecting GlobalMap.pcd points onto a camera frame."""
    im = cv2.imread(str(img_path))
    if im is None:
        return
    h, w = im.shape[:2]
    R_cm = T_cam_map[:3, :3]
    t_cm = T_cam_map[:3, 3]
    cam_pos = -(R_cm.T @ t_cm)
    d2 = np.sum((gmap_pts - cam_pos[None, :]) ** 2, axis=1)
    pts = gmap_pts[d2 <= 50.0 ** 2]
    p_c = (pts @ R_cm.T) + t_cm[None, :]
    p_c = p_c[p_c[:, 2] > 1.0]
    u = np.round(K[0, 0] * p_c[:, 0] / p_c[:, 2] + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * p_c[:, 1] / p_c[:, 2] + K[1, 2]).astype(np.int32)
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    im[v[inb], u[inb]] = (0, 255, 0)
    cv2.imwrite(str(out_path), im)


def _select_keyframes(T_map_base: np.ndarray, min_dist: float, min_yaw_deg: float) -> list[int]:
    """Select spatial keyframes along T_map_base based on translation and yaw thresholds."""
    if min_dist <= 0.0 and min_yaw_deg <= 0.0:
        return list(range(len(T_map_base)))
    selected = [0]
    min_yaw = math.radians(max(0.0, min_yaw_deg))
    for i in range(1, len(T_map_base)):
        d_pos = float(np.linalg.norm(T_map_base[i, :3, 3] - T_map_base[selected[-1], :3, 3]))
        d_rot = float(
            np.linalg.norm(
                Rotation.from_matrix(
                    T_map_base[selected[-1], :3, :3].T @ T_map_base[i, :3, :3]
                ).as_rotvec()
            )
        )
        if d_pos >= min_dist or d_rot >= min_yaw:
            selected.append(i)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a hybrid LiDAR+stereo TSDF surface mesh and multi-view UV texture for a global PCD map."
    )
    parser.add_argument("--input", type=Path, required=True, help="Extracted dataset directory.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for mesh.ply and textured_mesh.* (default: <input>/tsdf_hybrid).",
    )
    parser.add_argument("--pcd", type=Path, default=None, help="Override path to GlobalMap.pcd.")
    parser.add_argument("--urdf", type=Path, default=None, help="Override path to rover.urdf.")
    parser.add_argument("--left_dir", type=Path, default=None, help="Left images directory.")
    parser.add_argument("--right_dir", type=Path, default=None, help="Right images directory.")
    parser.add_argument("--left_mask_dir", type=Path, default=None, help="Left cart_mask directory.")
    parser.add_argument("--right_mask_dir", type=Path, default=None, help="Right cart_mask directory.")
    parser.add_argument(
        "--no_cart_mask",
        action="store_true",
        help="Ignore cart_mask/ directories and use URDF 3D rover projection mask instead.",
    )
    parser.add_argument("--left_info", type=Path, default=None, help="Left camera_info.yaml.")
    parser.add_argument("--right_info", type=Path, default=None, help="Right camera_info.yaml.")
    parser.add_argument("--livox_dir", type=Path, default=None, help="Directory of Livox .pcd scans.")
    parser.add_argument("--imu_csv", type=Path, default=None, help="Path to imu/data.csv.")
    parser.add_argument("--gps_csv", type=Path, default=None, help="Path to gps/data.csv.")
    parser.add_argument("--base_link", default="base_link", help="Base link name in URDF.")
    parser.add_argument("--livox_link", default="livox_frame", help="LiDAR link name in URDF.")
    parser.add_argument("--imu_link", default="imu_link", help="IMU link name in URDF.")
    parser.add_argument("--camera_link", default="zedxone_camera_link", help="Camera link name in URDF.")
    parser.add_argument("--max_sync_ms", type=float, default=50.0, help="Max left/right sync delta (ms).")
    parser.add_argument("--frame_step", type=int, default=1, help="Subsample input image pairs by stride.")
    parser.add_argument("--max_frames", type=int, default=-1, help="Optional cap on number of pairs.")
    parser.add_argument(
        "--stereo_baseline",
        type=float,
        default=-1.0,
        help="Optional known stereo baseline in meters (auto-estimated against LiDAR if < 0).",
    )
    parser.add_argument("--recompute_poses", action="store_true", help="Ignore cached trajectory_poses.npz.")
    parser.add_argument("--tsdf_scale", type=float, default=0.5, help="Image scale for TSDF integration.")
    parser.add_argument("--voxel_length", type=float, default=0.12, help="TSDF voxel size in meters.")
    parser.add_argument("--sdf_trunc", type=float, default=-1.0, help="TSDF truncation (-1 -> 5*voxel).")
    parser.add_argument("--depth_trunc", type=float, default=28.0, help="Max depth in meters.")
    parser.add_argument("--weight_threshold", type=float, default=2.0, help="Min TSDF weight for mesh.")
    parser.add_argument("--min_keyframe_dist", type=float, default=0.4, help="Min keyframe step (m).")
    parser.add_argument("--min_keyframe_yaw", type=float, default=3.0, help="Min keyframe yaw (deg).")
    parser.add_argument("--min_cluster_triangles", type=int, default=50, help="Prune tiny mesh islands.")
    parser.add_argument(
        "--max_tex_triangles",
        type=int,
        default=1_500_000,
        help="Decimate mesh to at most this many triangles before UV unwrapping (0 disables).",
    )
    parser.add_argument("--no_stereo", action="store_true", help="Use LiDAR-rendered depth only.")
    parser.add_argument("--no_bake_texture", action="store_true", help="Skip UV texture baking.")
    parser.add_argument("--tex_size", type=int, default=4096, help="UV texture atlas resolution.")
    parser.add_argument("--tex_gutter", type=float, default=4.0, help="UV chart gutter padding (px).")
    parser.add_argument("--tex_max_views", type=int, default=360, help="Max views used for UV baking.")
    parser.add_argument("--occ_eps", type=float, default=0.35, help="Ray occlusion tolerance (meters).")
    parser.add_argument("--angle_power", type=float, default=2.0, help="Cosine weight exponent.")
    parser.add_argument("--min_cos", type=float, default=0.04, help="Minimum surface view cosine.")
    parser.add_argument("--parallel_partitions", type=int, default=32, help="UVAtlas partition count.")
    parser.add_argument("--no_glb", action="store_true", help="Skip exporting .glb.")
    parser.add_argument("--mesh_filename", default="mesh.ply", help="Output vertex-colored mesh name.")
    parser.add_argument("--textured_prefix", default="textured_mesh", help="Output textured mesh prefix.")
    parser.add_argument("--device", default=None, help="PyTorch device (default: cuda if available).")
    args = parser.parse_args()

    in_dir: Path = args.input
    out_dir: Path = args.output or (in_dir / "tsdf_hybrid")
    out_dir.mkdir(parents=True, exist_ok=True)

    pcd_path = args.pcd or (in_dir / "GlobalMap.pcd")
    urdf_path = args.urdf or (in_dir / "rover.urdf")
    left_dir = args.left_dir or (in_dir / "zed_left" / "shortened")
    right_dir = args.right_dir or (in_dir / "zed_right" / "shortened")
    left_mask_dir: Path | None = None
    right_mask_dir: Path | None = None
    if not args.no_cart_mask:
        cand_lm = args.left_mask_dir or (in_dir / "zed_left" / "cart_mask")
        cand_rm = args.right_mask_dir or (in_dir / "zed_right" / "cart_mask")
        if cand_lm.is_dir():
            left_mask_dir = cand_lm
        if cand_rm.is_dir():
            right_mask_dir = cand_rm
    livox_dir = args.livox_dir or (in_dir / "livox" / "lidar")
    imu_csv = args.imu_csv or (in_dir / "imu" / "data.csv")
    gps_csv = args.gps_csv or (in_dir / "gps" / "data.csv")

    if not pcd_path.is_file():
        raise FileNotFoundError(f"Global PCD map not found: {pcd_path}")
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    print("[10%] Parsing URDF transforms and pairing left/right images...")
    urdf_tf = parse_urdf_transforms(urdf_path, base_link=args.base_link)
    T_base_livox = urdf_tf[args.livox_link]
    T_base_imu = urdf_tf.get(args.imu_link, np.eye(4, dtype=np.float64))
    T_base_cam_urdf = urdf_tf[args.camera_link]

    timestamps_ns, left_paths, right_paths = pair_stereo_images(
        left_dir,
        right_dir,
        max_sync_ms=args.max_sync_ms,
        frame_step=args.frame_step,
        max_frames=args.max_frames,
    )
    sample_im = cv2.imread(str(left_paths[0]))
    if sample_im is None:
        raise RuntimeError(f"Failed to read sample image: {left_paths[0]}")
    orig_hw = (int(sample_im.shape[0]), int(sample_im.shape[1]))
    K_l, D_l = load_camera_intrinsics(in_dir / "zed_left", orig_hw, info_yaml=args.left_info)
    K_r, D_r = load_camera_intrinsics(in_dir / "zed_right", orig_hw, info_yaml=args.right_info)
    print(f"Paired {len(timestamps_ns)} stereo frames at {orig_hw[1]}x{orig_hw[0]}.")

    print("[20%] Loading GlobalMap.pcd...")
    gmap = o3d.io.read_point_cloud(str(pcd_path))
    gmap_pts = np.asarray(gmap.points, dtype=np.float64)
    if len(gmap_pts) == 0:
        raise RuntimeError(f"Global PCD map is empty: {pcd_path}")

    poses_cache = out_dir / "trajectory_poses.npz"
    cached_full = None
    cached_traj = None
    if poses_cache.is_file() and not args.recompute_poses:
        cached = np.load(poses_cache)
        if len(cached["timestamps_ns"]) == len(timestamps_ns) and np.array_equal(
            cached["timestamps_ns"], timestamps_ns
        ):
            if "T_bc_l" in cached:
                cached_full = cached
            elif "T_map_base" in cached:
                cached_traj = cached

    if cached_full is not None:
        print(f"[35%] Loaded cached poses and calibrated extrinsics from {poses_cache}")
        T_map_base = cached_full["T_map_base"]
        T_bc_l = cached_full["T_bc_l"]
        T_bc_r = cached_full["T_bc_r"]
        R_rl = cached_full["R_rl"]
        t_rl = cached_full["t_rl"]
        ego_mask_l_full = cached_full["ego_mask_l_full"]
        ego_mask_r_full = cached_full["ego_mask_r_full"]
    else:
        if cached_traj is not None:
            print(f"[35%] Loaded cached LiDAR trajectory from {poses_cache}")
            T_map_base = cached_traj["T_map_base"]
        else:
            print("[30%] Localizing rover trajectory against GlobalMap.pcd...")
            gmap_ds = gmap.voxel_down_sample(0.20)
            gmap_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.8, max_nn=30))
            imu_ts, imu_gyro = load_imu_gyro(imu_csv, int(timestamps_ns[0]), int(timestamps_ns[-1]))
            _gps_ts, _gps_enu = load_gps_enu(gps_csv, int(timestamps_ns[0]), int(timestamps_ns[-1]))

            T_map_base, fitnesses, rmses = localize_trajectory(
                gmap_ds=gmap_ds,
                livox_dir=livox_dir,
                T_base_livox=T_base_livox,
                T_base_imu=T_base_imu,
                timestamps_ns=timestamps_ns,
                imu_ts=imu_ts,
                imu_gyro=imu_gyro,
            )
            print(
                f"Trajectory localized: median fitness={np.median(fitnesses):.3f}, "
                f"median RMSE={np.median(rmses):.3f} m"
            )
            # Save trajectory immediately so ICP work is preserved before downstream calibration.
            np.savez(poses_cache, timestamps_ns=timestamps_ns, T_map_base=T_map_base)

        print("[40%] Calibrating camera 6-DoF extrinsics and projecting URDF ego-chassis masks...")
        T_bc_nom_opt = np.eye(4, dtype=np.float64)
        T_bc_nom_opt[:3, :3] = T_base_cam_urdf[:3, :3] @ _R_LINK_TO_OPTICAL
        T_bc_nom_opt[:3, 3] = T_base_cam_urdf[:3, 3]
        ego_init_l = load_cart_mask(
            left_paths[0], left_mask_dir, orig_hw, project_urdf_ego_mask(T_bc_nom_opt, K_l, orig_hw)
        )
        ego_init_r = load_cart_mask(
            right_paths[0], right_mask_dir, orig_hw, project_urdf_ego_mask(T_bc_nom_opt, K_r, orig_hw)
        )

        T_bc_l, T_bc_r, R_rl, t_rl, _baseline = calibrate_camera_extrinsics(
            gmap_pts=gmap_pts,
            T_map_base=T_map_base,
            T_base_cam_urdf=T_base_cam_urdf,
            left_paths=left_paths,
            right_paths=right_paths,
            K_l=K_l,
            D_l=D_l,
            K_r=K_r,
            D_r=D_r,
            ego_mask_l_full=ego_init_l,
            ego_mask_r_full=ego_init_r,
            stereo_baseline_override=args.stereo_baseline,
        )

        ego_mask_l_full = project_urdf_ego_mask(T_bc_l, K_l, orig_hw)
        ego_mask_r_full = project_urdf_ego_mask(T_bc_r, K_r, orig_hw)

        np.savez(
            poses_cache,
            timestamps_ns=timestamps_ns,
            T_map_base=T_map_base,
            T_bc_l=T_bc_l,
            T_bc_r=T_bc_r,
            R_rl=R_rl,
            t_rl=t_rl,
            ego_mask_l_full=ego_mask_l_full,
            ego_mask_r_full=ego_mask_r_full,
        )
        _save_calib_overlay(
            out_dir / "calib_overlay_left.jpg",
            left_paths[0],
            gmap_pts,
            np.linalg.inv(T_map_base[0] @ T_bc_l),
            K_l,
        )
        _save_calib_overlay(
            out_dir / "calib_overlay_right.jpg",
            right_paths[0],
            gmap_pts,
            np.linalg.inv(T_map_base[0] @ T_bc_r),
            K_r,
        )

    kf_indices = _select_keyframes(T_map_base, args.min_keyframe_dist, args.min_keyframe_yaw)
    print(f"[55%] Selected {len(kf_indices)}/{len(timestamps_ns)} keyframes for hybrid TSDF fusion...")

    work_h = max(120, int(round(orig_hw[0] * args.tsdf_scale)))
    work_w = max(160, int(round(orig_hw[1] * args.tsdf_scale)))
    work_hw = (work_h, work_w)
    K_l_work = scale_intrinsics_array(K_l[None], orig_hw, work_hw)[0]
    K_r_work = scale_intrinsics_array(K_r[None], orig_hw, work_hw)[0]
    ego_l_work = cv2.resize(ego_mask_l_full.astype(np.uint8), (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 0
    ego_r_work = cv2.resize(ego_mask_r_full.astype(np.uint8), (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 0

    stereo_est = (
        None
        if args.no_stereo
        else StereoDepthEstimator(K_l_work, D_l, K_r_work, D_r, R_rl, t_rl, work_hw)
    )

    torch_device = _resolve_torch_device(args.device)
    sdf_trunc = args.sdf_trunc if args.sdf_trunc > 0 else 5.0 * args.voxel_length
    volume = _SparseTSDFVolume(
        voxel_size=float(args.voxel_length),
        block_resolution=8,
        initial_blocks=32768,
        device=torch_device,
    )

    # Use full-resolution GlobalMap points (voxel-0.05m floor only if huge) so near-road projections stay dense.
    gmap_render = np.asarray(gmap.voxel_down_sample(0.05).points, dtype=np.float64)

    if left_mask_dir is not None or right_mask_dir is not None:
        print(
            f"Using cart_mask directories (left={left_mask_dir is not None}, "
            f"right={right_mask_dir is not None}) to mask out cart body."
        )

    for idx in _iter_progress(kf_indices, desc="Fusing Hybrid TSDF"):
        T_mb = T_map_base[idx]
        T_cam_map_l = np.linalg.inv(T_mb @ T_bc_l)
        T_cam_map_r = np.linalg.inv(T_mb @ T_bc_r)

        bgr_l = cv2.imread(str(left_paths[idx]))
        bgr_r = cv2.imread(str(right_paths[idx]))
        if bgr_l is None or bgr_r is None:
            continue
        rgb_l = cv2.cvtColor(cv2.resize(bgr_l, (work_w, work_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        rgb_r = cv2.cvtColor(cv2.resize(bgr_r, (work_w, work_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

        cart_l = load_cart_mask(left_paths[idx], left_mask_dir, work_hw, ego_l_work)
        cart_r = load_cart_mask(right_paths[idx], right_mask_dir, work_hw, ego_r_work)

        d_lid_l = render_lidar_depth(gmap_render, T_cam_map_l, K_l_work, work_hw, args.depth_trunc)
        if stereo_est is not None:
            d_ste_l = stereo_est.estimate_left_depth(rgb_l, rgb_r, args.depth_trunc)
            d_hyb_l = merge_hybrid_depth(d_lid_l, d_ste_l, cart_l, args.depth_trunc)
        else:
            d_hyb_l = np.where(cart_l, 0.0, d_lid_l).astype(np.float32)

        d_lid_r = render_lidar_depth(gmap_render, T_cam_map_r, K_r_work, work_hw, args.depth_trunc)
        d_lid_r[cart_r] = 0.0

        for d_arr, rgb_arr, K_arr, ext_arr in (
            (d_hyb_l, rgb_l, K_l_work, T_cam_map_l),
            (d_lid_r, rgb_r, K_r_work, T_cam_map_r),
        ):
            d_t = torch.from_numpy(np.ascontiguousarray(d_arr, dtype=np.float32)).to(torch_device)
            c_t = torch.from_numpy(np.ascontiguousarray(rgb_arr, dtype=np.float32)).to(torch_device) / 255.0
            volume.integrate(
                depth=d_t,
                color=c_t,
                K=K_arr,
                extrinsic_4x4=ext_arr,
                depth_trunc=float(args.depth_trunc),
                sdf_trunc=float(sdf_trunc),
            )

    print(f"[75%] Extracting surface mesh from {volume.num_blocks:,} sparse voxel blocks...")
    mesh = volume.extract_triangle_mesh(weight_threshold=float(args.weight_threshold))
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise RuntimeError("Hybrid TSDF produced an empty mesh.")
    mesh = _remove_small_clusters(mesh, min_cluster_triangles=args.min_cluster_triangles)
    mesh.compute_vertex_normals()

    mesh_path = out_dir / args.mesh_filename
    save_tsdf_mesh(mesh, mesh_path)
    print(
        f"[80%] Saved surface mesh ({len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris) to {mesh_path}"
    )

    if args.no_bake_texture:
        return

    # Select up to tex_max_views views evenly across keyframes (including both left & right).
    n_kf = len(kf_indices)
    max_pairs = max(1, args.tex_max_views // 2)
    if n_kf > max_pairs:
        tex_sel = [kf_indices[i] for i in np.linspace(0, n_kf - 1, max_pairs, dtype=int)]
    else:
        tex_sel = kf_indices

    ray_hw = (max(120, orig_hw[0] // 4), max(160, orig_hw[1] // 4))
    K_l_ray = scale_intrinsics_array(K_l[None], orig_hw, ray_hw)[0]
    K_r_ray = scale_intrinsics_array(K_r[None], orig_hw, ray_hw)[0]
    ego_l_ray = cv2.resize(ego_mask_l_full.astype(np.uint8), (ray_hw[1], ray_hw[0]), interpolation=cv2.INTER_NEAREST) > 0
    ego_r_ray = cv2.resize(ego_mask_r_full.astype(np.uint8), (ray_hw[1], ray_hw[0]), interpolation=cv2.INTER_NEAREST) > 0

    tex_img_paths: list[Path] = []
    tex_K_img: list[np.ndarray] = []
    tex_K_ray: list[np.ndarray] = []
    tex_ext: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="lidar_stereo_depth_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        depth_paths: list[Path] = []
        for v_i, idx in enumerate(_iter_progress(tex_sel, desc="Preparing UV occlusion depths")):
            T_mb = T_map_base[idx]
            ext_l = np.linalg.inv(T_mb @ T_bc_l)
            ext_r = np.linalg.inv(T_mb @ T_bc_r)

            for side_tag, img_p, m_dir, K_full, K_ray, ext_m, ego_ray in (
                ("l", left_paths[idx], left_mask_dir, K_l, K_l_ray, ext_l, ego_l_ray),
                ("r", right_paths[idx], right_mask_dir, K_r, K_r_ray, ext_r, ego_r_ray),
            ):
                cart_ray = load_cart_mask(img_p, m_dir, ray_hw, ego_ray)
                # Rely on BVH mesh raycasts for surface occlusion; mark cart-body pixels at 0.01 m to skip them.
                d_ray = np.zeros(ray_hw, dtype=np.float32)
                d_ray[cart_ray] = 0.01
                dp = tmp_path / f"{v_i:05d}_{side_tag}.npy"
                np.save(dp, d_ray)
                depth_paths.append(dp)
                tex_img_paths.append(img_p)
                tex_K_img.append(K_full)
                tex_K_ray.append(K_ray)
                tex_ext.append(ext_m)

        tex_mesh = mesh
        if args.max_tex_triangles > 0 and len(mesh.triangles) > args.max_tex_triangles:
            print(
                f"Decimating mesh from {len(mesh.triangles):,} to {args.max_tex_triangles:,} "
                "triangles for UV unwrapping..."
            )
            tex_mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=int(args.max_tex_triangles)
            )
            tex_mesh.compute_vertex_normals()

        verts, vnorms, tris, tri_uvs, tex_u8 = bake_multiview_texture(
            mesh=tex_mesh,
            image_paths=tex_img_paths,
            intrinsics_img=np.stack(tex_K_img, axis=0),
            extrinsics=np.stack(tex_ext, axis=0),
            intrinsics_ray=np.stack(tex_K_ray, axis=0),
            ray_hw=ray_hw,
            depth_paths=depth_paths,
            tex_size=args.tex_size,
            gutter=args.tex_gutter,
            parallel_partitions=args.parallel_partitions,
            occ_eps=args.occ_eps,
            angle_power=args.angle_power,
            min_cos=args.min_cos,
            device=args.device,
        )

    obj_p, mtl_p, tex_p, glb_p = export_textured_mesh(
        output_dir=out_dir,
        prefix=args.textured_prefix,
        verts=verts,
        vnorms=vnorms,
        tris=tris,
        tri_uvs=tri_uvs,
        tex_u8=tex_u8,
        export_glb=not args.no_glb,
    )
    print(
        f"[100%] Saved textured mesh: {obj_p}, {mtl_p}, {tex_p}"
        + (f", {glb_p}" if glb_p else "")
    )


if __name__ == "__main__":
    main()
