"""Fuse VGGT RGB-D predictions into a colored TSDF mesh and bake multi-view UV textures."""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import (  # noqa: E402
    bake_multiview_texture,
    build_valid_pixel_mask,
    export_textured_mesh,
    load_source_metadata,
    resolve_frame_stems,
    resolve_fullres_frames,
    scale_intrinsics_array,
)


_SPINNER_FRAMES = ("|", "/", "-", "\\")


def _iter_progress(iterable, desc: str, total: int | None = None):
    """Yield items while rendering a compact spinner and percentage on one line."""
    if total is None:
        total = len(iterable)
    total = max(int(total), 1)
    for idx, item in enumerate(iterable, start=1):
        spin = _SPINNER_FRAMES[(idx - 1) % len(_SPINNER_FRAMES)]
        pct = int(idx * 100 / total)
        sys.stdout.write(f"\r{spin} {desc}: {pct:3d}% ({idx}/{total})   ")
        sys.stdout.flush()
        yield item
    sys.stdout.write(f"\r{desc}: 100% ({total}/{total})   \n")
    sys.stdout.flush()


def _warp_guide_rgb(
    guide_rgb_u8: np.ndarray,
    K_src: np.ndarray,
    K_dst: np.ndarray,
    dst_hw: tuple[int, int],
) -> np.ndarray:
    """Warp a high-res RGB image into dst camera intrinsics frame using exact affine K_dst @ inv(K_src)."""
    dst_h, dst_w = dst_hw
    if guide_rgb_u8.shape[0] == dst_h and guide_rgb_u8.shape[1] == dst_w and np.allclose(K_src, K_dst):
        return guide_rgb_u8
    affine = (K_dst @ np.linalg.inv(K_src))[:2, :]
    return cv2.warpAffine(
        guide_rgb_u8,
        affine,
        (dst_w, dst_h),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def upsample_depth_jbu_frame(
    depth_lo: np.ndarray,
    rgb_lo_u8: np.ndarray,
    rgb_hi_u8: np.ndarray,
    sigma_spatial: float = 1.0,
    sigma_color: float = 0.08,
    device: str | None = None,
) -> np.ndarray:
    """Edge-preserving joint bilateral upsampling of a depth map guided by a sharp RGB image."""
    h_lo, w_lo = depth_lo.shape
    h_hi, w_hi = rgb_hi_u8.shape[:2]
    if (h_hi, w_hi) == (h_lo, w_lo):
        return depth_lo.astype(np.float32)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():
        d_t = torch.from_numpy(np.ascontiguousarray(depth_lo, dtype=np.float32)).to(device)
        c_lo_t = (
            torch.from_numpy(np.ascontiguousarray(rgb_lo_u8, dtype=np.float32)).to(device) / 255.0
        )
        c_hi_t = (
            torch.from_numpy(np.ascontiguousarray(rgb_hi_u8, dtype=np.float32)).to(device) / 255.0
        )

        # Pad low-res grids by radius=2 so 5x5 neighborhoods stay in bounds cleanly.
        r = 2
        d_pad = F.pad(d_t[None, None], (r, r, r, r), mode="replicate")[0, 0]
        c_pad = F.pad(c_lo_t.permute(2, 0, 1)[None], (r, r, r, r), mode="replicate")[0]

        ys = torch.arange(h_hi, device=device, dtype=torch.float32) * (float(h_lo) / float(h_hi))
        xs = torch.arange(w_hi, device=device, dtype=torch.float32) * (float(w_lo) / float(w_hi))
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        iy0 = torch.round(gy).long().clamp(0, h_lo - 1)
        ix0 = torch.round(gx).long().clamp(0, w_lo - 1)

        # Pick d_ref from the valid 3x3 neighbor whose RGB color best matches the high-res guide pixel
        # so subpixel-shifted edges snap cleanly to the matching object side instead of dropping out.
        best_score = torch.full((h_hi, w_hi), float("inf"), device=device, dtype=torch.float32)
        d_ref = torch.zeros((h_hi, w_hi), device=device, dtype=torch.float32)
        for dy in (-1, 0, 1):
            ny = iy0 + dy + r
            for dx in (-1, 0, 1):
                nx = ix0 + dx + r
                d_cand = d_pad[ny, nx]
                c_cand = c_pad[:, ny, nx].permute(1, 2, 0)
                score = ((c_hi_t - c_cand) ** 2).sum(dim=-1) + 0.01 * (dy * dy + dx * dx)
                better = (d_cand > 0.0) & (score < best_score)
                best_score = torch.where(better, score, best_score)
                d_ref = torch.where(better, d_cand, d_ref)

        valid_center = (d_t[iy0, ix0] > 0.0) & (d_ref > 0.0)

        num = torch.zeros((h_hi, w_hi), device=device, dtype=torch.float32)
        den = torch.zeros((h_hi, w_hi), device=device, dtype=torch.float32)
        inv_2ss2 = 1.0 / (2.0 * sigma_spatial * sigma_spatial)
        inv_2sc2 = 1.0 / (2.0 * sigma_color * sigma_color)
        sigma_d = torch.clamp(0.08 * d_ref, min=0.03)
        inv_2sd2 = 1.0 / (2.0 * sigma_d * sigma_d)
        max_jump = torch.clamp(0.15 * d_ref, min=0.05)

        for dy in range(-r, r + 1):
            ny = iy0 + dy + r
            dist_y2 = (gy - (iy0 + dy).float()) ** 2
            for dx in range(-r, r + 1):
                nx = ix0 + dx + r
                dist2 = dist_y2 + (gx - (ix0 + dx).float()) ** 2
                d_nbr = d_pad[ny, nx]
                c_nbr = c_pad[:, ny, nx].permute(1, 2, 0)

                nbr_valid = valid_center & (d_nbr > 0.0) & (torch.abs(d_nbr - d_ref) <= max_jump)
                color_diff2 = ((c_hi_t - c_nbr) ** 2).sum(dim=-1)
                depth_diff2 = (d_nbr - d_ref) ** 2
                w = torch.exp(-(dist2 * inv_2ss2 + color_diff2 * inv_2sc2 + depth_diff2 * inv_2sd2))
                w = torch.where(nbr_valid, w, 0.0)

                num += w * d_nbr
                den += w

        d_hi = torch.where(den > 1e-8, num / den.clamp_min(1e-8), d_ref)
        d_hi = torch.where(valid_center, d_hi, 0.0)
        return d_hi.cpu().numpy().astype(np.float32)


def load_rgbd_dataset(
    input_dir: Path,
    cameras_prefix: str = "cameras",
) -> dict[str, np.ndarray | list[str] | None]:
    """Load cameras, preprocessed RGB images, depth maps, and optional depth_conf from a VGGT output folder."""
    npz_path = input_dir / f"{cameras_prefix}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Camera parameters file not found: {npz_path}")

    cam_data = np.load(npz_path)
    filenames = [str(name) for name in cam_data["filenames"]]
    intrinsics = np.asarray(cam_data["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(cam_data["extrinsics"], dtype=np.float64)

    images_dir = input_dir / "images"
    depth_dir = input_dir / "depth"
    conf_dir = input_dir / "depth_conf"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed RGB directory not found: {images_dir}")
    if not depth_dir.is_dir():
        raise FileNotFoundError(f"Depth directory not found: {depth_dir}")

    stems = resolve_frame_stems(filenames)
    images_list = []
    depths_list = []
    confs_list = []
    has_conf = conf_dir.is_dir()

    for stem in _iter_progress(stems, desc="Loading RGB-D frames"):
        img_path = images_dir / f"{stem}.png"
        depth_path = depth_dir / f"{stem}.npy"
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing RGB frame: {img_path}")
        if not depth_path.is_file():
            raise FileNotFoundError(f"Missing depth map: {depth_path}")

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read RGB frame: {img_path}")
        images_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        depths_list.append(np.load(depth_path).astype(np.float32))

        if has_conf:
            conf_path = conf_dir / f"{stem}.npy"
            if not conf_path.is_file():
                has_conf = False
            else:
                confs_list.append(np.load(conf_path).astype(np.float32))

    return {
        "filenames": filenames,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "images_rgb_u8": np.stack(images_list, axis=0),
        "depths": np.stack(depths_list, axis=0),
        "depth_confs": np.stack(confs_list, axis=0) if has_conf and confs_list else None,
    }


def _to_extrinsic_4x4(extrinsic: np.ndarray) -> np.ndarray:
    """Normalize a (3, 4) or (4, 4) world-to-camera matrix to float64 (4, 4)."""
    ext = np.asarray(extrinsic, dtype=np.float64)
    if ext.shape == (4, 4):
        return ext
    if ext.shape == (3, 4):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :] = ext
        return mat
    raise ValueError(f"Expected extrinsic shape (3, 4) or (4, 4), got {ext.shape}")


def _remove_small_clusters(mesh, min_cluster_triangles: int):
    """Remove disconnected triangle clusters smaller than min_cluster_triangles."""
    if min_cluster_triangles <= 0 or len(mesh.triangles) == 0:
        return mesh

    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    if len(cluster_n_triangles) == 0:
        return mesh

    remove_mask = cluster_n_triangles[triangle_clusters] < int(min_cluster_triangles)
    if remove_mask.all():
        largest_idx = int(np.argmax(cluster_n_triangles))
        remove_mask = triangle_clusters != largest_idx

    if remove_mask.any():
        mesh.remove_triangles_by_mask(remove_mask)
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
    return mesh


def _resolve_torch_device(device: str | None) -> torch.device:
    """Normalize Open3D-style ('CPU:0', 'CUDA:0') or PyTorch device strings."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = device.strip().lower()
    if norm.startswith("cpu"):
        return torch.device("cpu")
    if norm.startswith("cuda"):
        return torch.device(norm if ":" in norm else "cuda")
    return torch.device(device)


class _SparseTSDFVolume:
    """Sparse hashed voxel-block TSDF volume implemented in PyTorch (CUDA or CPU)."""

    _KEY_OFFSET = 1 << 20
    _KEY_MASK = (1 << 21) - 1

    def __init__(
        self,
        voxel_size: float,
        block_resolution: int = 8,
        initial_blocks: int = 16384,
        device: torch.device | str = "cuda",
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.block_resolution = int(block_resolution)
        self.block_size = self.voxel_size * self.block_resolution
        self.voxels_per_block = self.block_resolution ** 3
        self.device = torch.device(device)

        self.capacity = int(initial_blocks)
        self.num_blocks = 0
        self.sorted_keys = torch.empty((0,), dtype=torch.int64, device=self.device)
        self.key_to_slot = torch.empty((0,), dtype=torch.int64, device=self.device)
        self.tsdf = torch.zeros((self.capacity, self.voxels_per_block), dtype=torch.float32, device=self.device)
        self.weight = torch.zeros((self.capacity, self.voxels_per_block), dtype=torch.float32, device=self.device)
        self.color = torch.zeros((self.capacity, self.voxels_per_block, 3), dtype=torch.float32, device=self.device)

        r = torch.arange(self.block_resolution, dtype=torch.float32, device=self.device)
        gz, gy, gx = torch.meshgrid(r, r, r, indexing="ij")
        # Offset by +0.5 voxel so coordinates represent voxel centers.
        self.local_voxel_offsets = (
            torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3) + 0.5
        ) * self.voxel_size

    @classmethod
    def _pack_keys(cls, coords: torch.Tensor) -> torch.Tensor:
        c = coords.to(torch.int64) + cls._KEY_OFFSET
        return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]

    @classmethod
    def _unpack_keys(cls, keys: torch.Tensor) -> torch.Tensor:
        bx = ((keys >> 42) & cls._KEY_MASK) - cls._KEY_OFFSET
        by = ((keys >> 21) & cls._KEY_MASK) - cls._KEY_OFFSET
        bz = (keys & cls._KEY_MASK) - cls._KEY_OFFSET
        return torch.stack([bx, by, bz], dim=-1)

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new_cap = max(self.capacity * 2, needed)
        new_tsdf = torch.zeros((new_cap, self.voxels_per_block), dtype=torch.float32, device=self.device)
        new_weight = torch.zeros((new_cap, self.voxels_per_block), dtype=torch.float32, device=self.device)
        new_color = torch.zeros((new_cap, self.voxels_per_block, 3), dtype=torch.float32, device=self.device)
        if self.num_blocks > 0:
            new_tsdf[: self.num_blocks] = self.tsdf[: self.num_blocks]
            new_weight[: self.num_blocks] = self.weight[: self.num_blocks]
            new_color[: self.num_blocks] = self.color[: self.num_blocks]
        self.tsdf = new_tsdf
        self.weight = new_weight
        self.color = new_color
        self.capacity = new_cap

    def _allocate_blocks(self, unique_keys: torch.Tensor) -> torch.Tensor:
        if self.num_blocks == 0:
            n_new = unique_keys.numel()
            self._ensure_capacity(n_new)
            slots = torch.arange(n_new, dtype=torch.int64, device=self.device)
            self.sorted_keys = unique_keys
            self.key_to_slot = slots
            self.num_blocks = n_new
            return slots

        pos = torch.searchsorted(self.sorted_keys, unique_keys)
        in_bounds = pos < self.num_blocks
        matched = torch.zeros_like(in_bounds)
        if in_bounds.any():
            matched[in_bounds] = self.sorted_keys[pos[in_bounds]] == unique_keys[in_bounds]

        if not matched.all():
            new_keys = unique_keys[~matched]
            n_new = new_keys.numel()
            self._ensure_capacity(self.num_blocks + n_new)
            new_slots = torch.arange(
                self.num_blocks, self.num_blocks + n_new, dtype=torch.int64, device=self.device
            )
            all_keys = torch.cat([self.sorted_keys, new_keys], dim=0)
            all_slots = torch.cat([self.key_to_slot, new_slots], dim=0)
            order = torch.argsort(all_keys)
            self.sorted_keys = all_keys[order]
            self.key_to_slot = all_slots[order]
            self.num_blocks += n_new
            pos = torch.searchsorted(self.sorted_keys, unique_keys)

        return self.key_to_slot[pos]

    @torch.no_grad()
    def integrate(
        self,
        depth: torch.Tensor,
        color: torch.Tensor,
        K: np.ndarray,
        extrinsic_4x4: np.ndarray,
        depth_trunc: float,
        sdf_trunc: float,
    ) -> None:
        h, w = depth.shape
        valid_px = (depth > 0.0) & (depth <= depth_trunc)
        if not valid_px.any():
            return

        K_f = np.asarray(K, dtype=np.float64)
        fx, fy, cx, cy = float(K_f[0, 0]), float(K_f[1, 1]), float(K_f[0, 2]), float(K_f[1, 2])

        ext = torch.from_numpy(np.asarray(extrinsic_4x4, dtype=np.float32)).to(self.device)
        R_cw = ext[:3, :3]
        t_cw = ext[:3, 3]
        ext_inv = torch.linalg.inv(ext)
        R_wc = ext_inv[:3, :3]
        t_wc = ext_inv[:3, 3]

        ys, xs = torch.nonzero(valid_px, as_tuple=True)
        d_vals = depth[ys, xs]
        x_c = (xs.float() - cx) * (d_vals / fx)
        y_c = (ys.float() - cy) * (d_vals / fy)
        pts_c = torch.stack([x_c, y_c, d_vals], dim=-1)
        ray_dirs_c = pts_c / d_vals.unsqueeze(-1)

        # Sample along the truncation band around each surface hit to discover touched blocks.
        sample_offsets = torch.tensor(
            [-sdf_trunc, -0.5 * sdf_trunc, 0.0, 0.5 * sdf_trunc, sdf_trunc],
            dtype=torch.float32,
            device=self.device,
        )
        all_keys = []
        for off in sample_offsets:
            d_s = torch.clamp(d_vals + off, min=1e-4, max=depth_trunc)
            p_w = (ray_dirs_c * d_s.unsqueeze(-1)) @ R_wc.T + t_wc
            b_coords = torch.floor(p_w / self.block_size).to(torch.int64)
            all_keys.append(self._pack_keys(b_coords))
        frame_keys = torch.unique(torch.cat(all_keys, dim=0))
        slots = self._allocate_blocks(frame_keys)

        # Integrate in block chunks to keep peak VRAM bounded on dense frames.
        block_origins = self._unpack_keys(frame_keys).float() * self.block_size
        chunk_blocks = 16384
        for start in range(0, frame_keys.numel(), chunk_blocks):
            end = min(start + chunk_blocks, frame_keys.numel())
            sl = slots[start:end]
            pts_w = block_origins[start:end, None, :] + self.local_voxel_offsets[None, :, :]
            pts_cam = pts_w @ R_cw.T + t_cw
            z = pts_cam[..., 2]
            in_front = z > 1e-4

            inv_z = torch.where(in_front, 1.0 / z.clamp_min(1e-4), 0.0)
            iu = torch.round(fx * pts_cam[..., 0] * inv_z + cx).long()
            iv = torch.round(fy * pts_cam[..., 1] * inv_z + cy).long()
            in_img = in_front & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)

            iu_c = iu.clamp(0, w - 1)
            iv_c = iv.clamp(0, h - 1)
            d_obs = depth[iv_c, iu_c]
            c_obs = color[iv_c, iu_c]

            sdf = d_obs - z
            valid_vox = in_img & (d_obs > 0.0) & (d_obs <= depth_trunc) & (sdf >= -sdf_trunc)
            if not valid_vox.any():
                continue

            tsdf_val = torch.clamp(sdf / sdf_trunc, -1.0, 1.0)
            w_old = self.weight[sl]
            w_new = torch.where(valid_vox, w_old + 1.0, w_old)
            safe_w = w_new.clamp_min(1.0)

            self.tsdf[sl] = torch.where(
                valid_vox, (self.tsdf[sl] * w_old + tsdf_val) / safe_w, self.tsdf[sl]
            )
            self.color[sl] = torch.where(
                valid_vox.unsqueeze(-1),
                (self.color[sl] * w_old.unsqueeze(-1) + c_obs) / safe_w.unsqueeze(-1),
                self.color[sl],
            )
            self.weight[sl] = w_new

    def extract_triangle_mesh(self, weight_threshold: float):
        """Extract a colored Open3D TriangleMesh via chunked Marching Cubes."""
        import open3d as o3d
        from skimage.measure import marching_cubes

        if self.num_blocks == 0:
            return o3d.geometry.TriangleMesh()

        active_slots = self.key_to_slot
        active_keys = self.sorted_keys

        # Keep blocks that have at least one voxel meeting the weight threshold.
        w_all = self.weight[active_slots]
        t_all = self.tsdf[active_slots]
        has_weight = (w_all >= weight_threshold).any(dim=1)
        if not has_weight.any():
            return o3d.geometry.TriangleMesh()

        sel_keys = active_keys[has_weight]
        sel_slots = active_slots[has_weight]
        # Only blocks near the zero-crossing can generate surface triangles;
        # we still keep all weighted blocks in `sel_keys` for neighbor lookups.
        w_sel = w_all[has_weight]
        t_sel = t_all[has_weight]
        near_zero = ((w_sel >= weight_threshold) & (t_sel.abs() < 0.99)).any(dim=1)
        if not near_zero.any():
            return o3d.geometry.TriangleMesh()

        bcoords = self._unpack_keys(sel_keys).cpu().numpy()
        surf_bcoords = self._unpack_keys(sel_keys[near_zero]).cpu().numpy()
        tsdf_np = (
            self.tsdf[sel_slots]
            .reshape(-1, self.block_resolution, self.block_resolution, self.block_resolution)
            .permute(0, 3, 2, 1)  # (N, X, Y, Z)
            .cpu()
            .numpy()
        )
        weight_np = (
            self.weight[sel_slots]
            .reshape(-1, self.block_resolution, self.block_resolution, self.block_resolution)
            .permute(0, 3, 2, 1)
            .cpu()
            .numpy()
        )
        color_np = (
            self.color[sel_slots]
            .reshape(-1, self.block_resolution, self.block_resolution, self.block_resolution, 3)
            .permute(0, 3, 2, 1, 4)
            .cpu()
            .numpy()
        )

        sel_keys_np = sel_keys.cpu().numpy()
        macro_blocks = 16  # 16x16x16 blocks = 128x128x128 voxels per chunk
        macro_coords = np.floor_divide(surf_bcoords, macro_blocks)
        unique_macros = np.unique(macro_coords, axis=0)
        print(
            f"Running chunked Marching Cubes over {len(unique_macros)} macro-chunks "
            f"({len(sel_keys_np):,} active blocks, {len(surf_bcoords):,} surface blocks)..."
        )

        B = self.block_resolution
        chunk_vox = macro_blocks * B
        pad_vox = chunk_vox + 1  # +1 overlap to stitch chunk boundaries cleanly

        g = np.arange(macro_blocks + 1, dtype=np.int64)
        gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
        rel_offsets = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # ((M+1)^3, 3)
        full_mask = (
            (rel_offsets[:, 0] < macro_blocks)
            & (rel_offsets[:, 1] < macro_blocks)
            & (rel_offsets[:, 2] < macro_blocks)
        )

        all_verts = []
        all_faces = []
        all_colors = []
        vert_offset = 0

        for mx, my, mz in _iter_progress(unique_macros, desc="Marching Cubes"):
            bx0, by0, bz0 = int(mx) * macro_blocks, int(my) * macro_blocks, int(mz) * macro_blocks
            cand = rel_offsets + np.array([bx0, by0, bz0], dtype=np.int64)
            cand_c = cand + self._KEY_OFFSET
            cand_keys = (cand_c[:, 0] << 42) | (cand_c[:, 1] << 21) | cand_c[:, 2]
            pos = np.searchsorted(sel_keys_np, cand_keys)
            in_b = pos < len(sel_keys_np)
            hit = np.zeros_like(in_b)
            hit[in_b] = sel_keys_np[pos[in_b]] == cand_keys[in_b]
            if not hit.any():
                continue

            tsdf_c = np.ones((pad_vox, pad_vox, pad_vox), dtype=np.float32)
            weight_c = np.zeros((pad_vox, pad_vox, pad_vox), dtype=np.float32)
            color_c = np.zeros((pad_vox, pad_vox, pad_vox, 3), dtype=np.float32)

            hit_interior = hit & full_mask
            if hit_interior.any():
                idxs = pos[hit_interior]
                offs = rel_offsets[hit_interior] * B
                # Scatter interior blocks in one loop over matched blocks only.
                for idx, (x0, y0, z0) in zip(idxs, offs):
                    tsdf_c[x0 : x0 + B, y0 : y0 + B, z0 : z0 + B] = tsdf_np[idx]
                    weight_c[x0 : x0 + B, y0 : y0 + B, z0 : z0 + B] = weight_np[idx]
                    color_c[x0 : x0 + B, y0 : y0 + B, z0 : z0 + B] = color_np[idx]

            hit_border = hit & (~full_mask)
            if hit_border.any():
                for idx, (dx, dy, dz) in zip(pos[hit_border], rel_offsets[hit_border]):
                    nx = B if dx < macro_blocks else 1
                    ny = B if dy < macro_blocks else 1
                    nz = B if dz < macro_blocks else 1
                    x0, y0, z0 = int(dx) * B, int(dy) * B, int(dz) * B
                    tsdf_c[x0 : x0 + nx, y0 : y0 + ny, z0 : z0 + nz] = tsdf_np[idx, :nx, :ny, :nz]
                    weight_c[x0 : x0 + nx, y0 : y0 + ny, z0 : z0 + nz] = weight_np[idx, :nx, :ny, :nz]
                    color_c[x0 : x0 + nx, y0 : y0 + ny, z0 : z0 + nz] = color_np[idx, :nx, :ny, :nz]

            valid_mask = weight_c >= weight_threshold
            if not valid_mask.any():
                continue
            vals = tsdf_c[valid_mask]
            if vals.min() > 0.0 or vals.max() < 0.0:
                continue

            try:
                verts, faces, _, _ = marching_cubes(
                    tsdf_c,
                    level=0.0,
                    spacing=(self.voxel_size, self.voxel_size, self.voxel_size),
                    gradient_direction="ascent",
                    mask=valid_mask,
                )
            except (ValueError, RuntimeError):
                continue

            if len(verts) == 0 or len(faces) == 0:
                continue

            # Trilinearly interpolate vertex colors in local voxel coordinates.
            vc = verts / self.voxel_size
            i0 = np.floor(vc).astype(np.int32)
            f = vc - i0
            i0 = np.clip(i0, 0, pad_vox - 2)
            i1 = i0 + 1
            fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]

            c000 = color_c[i0[:, 0], i0[:, 1], i0[:, 2]]
            c100 = color_c[i1[:, 0], i0[:, 1], i0[:, 2]]
            c010 = color_c[i0[:, 0], i1[:, 1], i0[:, 2]]
            c110 = color_c[i1[:, 0], i1[:, 1], i0[:, 2]]
            c001 = color_c[i0[:, 0], i0[:, 1], i1[:, 2]]
            c101 = color_c[i1[:, 0], i0[:, 1], i1[:, 2]]
            c011 = color_c[i0[:, 0], i1[:, 1], i1[:, 2]]
            c111 = color_c[i1[:, 0], i1[:, 1], i1[:, 2]]

            c00 = c000 * (1.0 - fx) + c100 * fx
            c10 = c010 * (1.0 - fx) + c110 * fx
            c01 = c001 * (1.0 - fx) + c101 * fx
            c11 = c011 * (1.0 - fx) + c111 * fx
            c0 = c00 * (1.0 - fy) + c10 * fy
            c1 = c01 * (1.0 - fy) + c11 * fy
            v_colors = np.clip(c0 * (1.0 - fz) + c1 * fz, 0.0, 1.0)

            origin = np.array([bx0, by0, bz0], dtype=np.float64) * self.block_size + 0.5 * self.voxel_size
            all_verts.append(verts.astype(np.float64) + origin)
            all_faces.append(faces.astype(np.int32) + vert_offset)
            all_colors.append(v_colors.astype(np.float64))
            vert_offset += len(verts)

        mesh = o3d.geometry.TriangleMesh()
        if not all_verts:
            return mesh

        mesh.vertices = o3d.utility.Vector3dVector(np.concatenate(all_verts, axis=0))
        mesh.triangles = o3d.utility.Vector3iVector(np.concatenate(all_faces, axis=0))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(all_colors, axis=0))
        mesh.merge_close_vertices(self.voxel_size * 1e-3)
        return mesh


def fuse_tsdf_mesh(
    images_rgb_u8: np.ndarray,
    depths: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    valid_masks: np.ndarray | None = None,
    voxel_length: float = 0.0025,
    sdf_trunc: float | None = None,
    depth_trunc: float = 2.5,
    weight_threshold: float | None = None,
    min_cluster_triangles: int = 50,
    tsdf_upscale: int = 2,
    guide_image_paths: Sequence[Path] | None = None,
    guide_intrinsics: np.ndarray | None = None,
    block_resolution: int = 8,
    block_count: int = 16384,
    device: str | None = None,
):
    """Fuse RGB-D frames into a colored Open3D TriangleMesh via sparse PyTorch TSDF."""
    import open3d as o3d

    depths = np.asarray(depths, dtype=np.float32)
    if depths.ndim == 4 and depths.shape[-1] == 1:
        depths = depths.squeeze(-1)
    images_rgb_u8 = np.asarray(images_rgb_u8, dtype=np.uint8)
    num_frames, height, width = depths.shape

    if images_rgb_u8.shape != (num_frames, height, width, 3):
        raise ValueError(
            f"Expected images shape {(num_frames, height, width, 3)}, got {images_rgb_u8.shape}"
        )
    if voxel_length <= 0:
        raise ValueError(f"voxel_length must be positive, got {voxel_length}")
    if depth_trunc <= 0:
        raise ValueError(f"depth_trunc must be positive, got {depth_trunc}")
    if tsdf_upscale < 1:
        raise ValueError(f"tsdf_upscale must be >= 1, got {tsdf_upscale}")

    if sdf_trunc is None or sdf_trunc <= 0:
        sdf_trunc = 5.0 * voxel_length

    if weight_threshold is None or weight_threshold < 0:
        weight_threshold = 1.0 if num_frames >= 3 else 0.0

    dst_h = int(height * tsdf_upscale)
    dst_w = int(width * tsdf_upscale)
    intrinsics_tsdf = (
        scale_intrinsics_array(intrinsics, (height, width), (dst_h, dst_w))
        if tsdf_upscale > 1
        else np.asarray(intrinsics, dtype=np.float64)
    )
    use_jbu = tsdf_upscale > 1
    if use_jbu:
        guide_src = "original-res images" if guide_image_paths is not None else "preprocessed images"
        print(
            f"Upsampling depth & color {tsdf_upscale}x to {dst_w}x{dst_h} "
            f"via joint bilateral upsampling ({guide_src})..."
        )

    torch_device = _resolve_torch_device(device)
    print(f"Integrating TSDF on PyTorch device: {torch_device}...")
    volume = _SparseTSDFVolume(
        voxel_size=float(voxel_length),
        block_resolution=int(block_resolution),
        initial_blocks=int(block_count),
        device=torch_device,
    )

    valid_depth_samples = []
    for idx in _iter_progress(range(num_frames), desc="Integrating TSDF"):
        depth_frame = np.where(np.isfinite(depths[idx]) & (depths[idx] > 0.0), depths[idx], 0.0).astype(
            np.float32
        )
        if valid_masks is not None:
            depth_frame = np.where(valid_masks[idx], depth_frame, 0.0).astype(np.float32)

        pos = depth_frame[depth_frame > 0.0]
        if pos.size > 0:
            valid_depth_samples.append(pos)

        rgb_frame = images_rgb_u8[idx]
        if use_jbu:
            if guide_image_paths is not None and guide_intrinsics is not None:
                bgr_hi = cv2.imread(str(guide_image_paths[idx]), cv2.IMREAD_COLOR)
                if bgr_hi is None:
                    raise RuntimeError(f"Failed to read guide image: {guide_image_paths[idx]}")
                rgb_hi_src = cv2.cvtColor(bgr_hi, cv2.COLOR_BGR2RGB)
                rgb_hi = _warp_guide_rgb(
                    rgb_hi_src,
                    K_src=guide_intrinsics[idx],
                    K_dst=intrinsics_tsdf[idx],
                    dst_hw=(dst_h, dst_w),
                )
            else:
                rgb_hi = cv2.resize(rgb_frame, (dst_w, dst_h), interpolation=cv2.INTER_CUBIC)
            depth_frame = upsample_depth_jbu_frame(
                depth_frame, rgb_frame, rgb_hi, device=str(torch_device)
            )
            rgb_frame = rgb_hi

        depth_t = torch.from_numpy(np.ascontiguousarray(depth_frame, dtype=np.float32)).to(torch_device)
        color_t = torch.from_numpy(np.ascontiguousarray(rgb_frame, dtype=np.float32)).to(torch_device) / 255.0
        volume.integrate(
            depth=depth_t,
            color=color_t,
            K=intrinsics_tsdf[idx],
            extrinsic_4x4=_to_extrinsic_4x4(extrinsics[idx]),
            depth_trunc=float(depth_trunc),
            sdf_trunc=float(sdf_trunc),
        )

    if valid_depth_samples:
        all_pos = np.concatenate(valid_depth_samples)
        p95 = float(np.percentile(all_pos, 95))
        frac_truncated = float((all_pos > depth_trunc).mean())
        print(
            f"TSDF valid depth range: min={all_pos.min():.3f}, median={np.median(all_pos):.3f}, "
            f"p95={p95:.3f}, max={all_pos.max():.3f} (depth_trunc={depth_trunc:.3f}, "
            f"truncated={frac_truncated * 100:.1f}%)"
        )
        if frac_truncated > 0.10:
            print(
                f"[Info] {frac_truncated * 100:.1f}% of valid pixels exceed depth_trunc={depth_trunc:.3f}; "
                "increase --depth_trunc if distant geometry is clipped."
            )

    print(f"Extracting triangle mesh from {volume.num_blocks:,} sparse voxel blocks...")
    mesh = volume.extract_triangle_mesh(weight_threshold=float(weight_threshold))
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise RuntimeError(
            "TSDF fusion produced an empty mesh. Check depth_trunc, voxel_length, or weight_threshold."
        )

    if mesh.has_vertex_colors():
        cols = np.clip(np.asarray(mesh.vertex_colors), 0.0, 1.0)
        mesh.vertex_colors = o3d.utility.Vector3dVector(cols)

    mesh = _remove_small_clusters(mesh, min_cluster_triangles=min_cluster_triangles)
    mesh.compute_vertex_normals()
    return mesh


def save_tsdf_mesh(mesh, output_path: Path) -> None:
    """Save an Open3D TriangleMesh with vertex colors to disk."""
    import open3d as o3d

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_triangle_mesh(str(output_path), mesh, write_vertex_colors=True)
    if not ok:
        raise RuntimeError(f"Failed to write triangle mesh to {output_path}")


def _resolve_outputs(output_arg: Path | None, input_dir: Path, mesh_filename: str) -> tuple[Path, Path]:
    """Resolve output directory and mesh file path from --output (directory or .ply path)."""
    if output_arg is None:
        out_dir = input_dir / "tsdf"
        return out_dir, out_dir / mesh_filename
    if output_arg.suffix.lower() in {".ply", ".obj", ".stl", ".off", ".gltf", ".glb"}:
        return output_arg.parent, output_arg
    return output_arg, output_arg / mesh_filename


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fuse VGGT RGB-D predictions into a TSDF mesh and automatically bake multi-view UV textures."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Output folder produced by vggt/export_pcd.py (containing images/, depth/, cameras.npz).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (or .ply file path) for mesh.ply and textured_mesh.* (default: <input>/tsdf).",
    )
    parser.add_argument(
        "--mesh_filename",
        default="mesh.ply",
        help="Filename for the vertex-colored TSDF mesh inside --output folder (default: mesh.ply).",
    )
    parser.add_argument(
        "--textured_prefix",
        default="textured_mesh",
        help="Filename prefix for UV-textured outputs (.obj/.mtl/.png/.glb, default: textured_mesh).",
    )
    parser.add_argument(
        "--cameras_prefix",
        default="cameras",
        help="Filename prefix for camera .npz file inside --input (default: cameras).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional source video or original-res image folder (auto-read from source_meta.json if omitted).",
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=None,
        help="Video sampling FPS override when --video is used (auto-read from source_meta.json if omitted).",
    )
    parser.add_argument(
        "--voxel_length",
        type=float,
        default=0.0025,
        help="TSDF voxel size in VGGT scene units (default: 0.0025).",
    )
    parser.add_argument(
        "--tsdf_upscale",
        type=int,
        default=2,
        help="Edge-guided depth/RGB upsampling factor before TSDF integration (1 disables, default: 2).",
    )
    parser.add_argument(
        "--sdf_trunc",
        type=float,
        default=-1.0,
        help="TSDF truncation distance in VGGT units (-1 uses 5.0 * voxel_length).",
    )
    parser.add_argument(
        "--depth_trunc",
        type=float,
        default=2.5,
        help="Maximum depth integrated into TSDF in VGGT units (default: 2.5).",
    )
    parser.add_argument(
        "--weight_threshold",
        type=float,
        default=-1.0,
        help="Minimum TSDF voxel weight for mesh extraction (-1 uses 1.0 for >=3 frames, 0.0 otherwise).",
    )
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=-1.0,
        help="Lowest-confidence depth percentile to mask out (-1 uses source_meta.json or 25.0).",
    )
    parser.add_argument(
        "--mask_black_bg",
        action="store_true",
        help="Mask out near-black background pixels before TSDF fusion.",
    )
    parser.add_argument(
        "--mask_white_bg",
        action="store_true",
        help="Mask out near-white background pixels before TSDF fusion.",
    )
    parser.add_argument(
        "--min_cluster_triangles",
        type=int,
        default=50,
        help="Remove disconnected triangle clusters smaller than this threshold (0 disables, default: 50).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device for TSDF fusion (default: cuda if available else cpu; also accepts CPU:0/CUDA:0).",
    )
    parser.add_argument(
        "--no_bake_texture",
        action="store_true",
        help="Skip automatic UV unwrapping and multi-view texture baking after TSDF fusion.",
    )
    parser.add_argument(
        "--tex_size",
        type=int,
        default=4096,
        help="UV texture atlas resolution (default: 4096).",
    )
    parser.add_argument(
        "--tex_gutter",
        type=float,
        default=4.0,
        help="UV chart gutter padding in pixels (default: 4.0).",
    )
    parser.add_argument(
        "--parallel_partitions",
        type=int,
        default=32,
        help="Parallel partition count for Open3D UV unwrapping (default: 32).",
    )
    parser.add_argument(
        "--occ_eps",
        type=float,
        default=0.015,
        help="Ray-hit occlusion tolerance in VGGT scene units (default: 0.015).",
    )
    parser.add_argument(
        "--angle_power",
        type=float,
        default=4.0,
        help="Grazing-angle weighting exponent for multi-view blending (default: 4.0).",
    )
    parser.add_argument(
        "--min_cos",
        type=float,
        default=0.15,
        help="Minimum camera-to-surface cosine angle for texture contribution (default: 0.15).",
    )
    parser.add_argument(
        "--no_depth_check",
        action="store_true",
        help="Disable VGGT depth consistency check during UV texture baking.",
    )
    parser.add_argument(
        "--no_orig_res",
        action="store_true",
        help="Use preprocessed VGGT images/ instead of transient original-resolution frames for JBU & baking.",
    )
    parser.add_argument(
        "--no_glb",
        action="store_true",
        help="Skip writing a .glb file alongside textured .obj/.mtl/.png.",
    )
    parser.add_argument(
        "--tex_device",
        default=None,
        help="PyTorch device for UV texture baking (default: cuda if available else cpu).",
    )
    args = parser.parse_args()

    meta = load_source_metadata(args.input)
    conf_threshold = (
        float(meta.get("conf_threshold", 25.0))
        if args.conf_threshold < 0
        else float(args.conf_threshold)
    )
    mask_black_bg = args.mask_black_bg or bool(meta.get("mask_black_bg", False))
    mask_white_bg = args.mask_white_bg or bool(meta.get("mask_white_bg", False))

    print("[25%] Loading RGB-D dataset...")
    data = load_rgbd_dataset(args.input, cameras_prefix=args.cameras_prefix)
    filenames = data["filenames"]
    depths = data["depths"]
    images_rgb_u8 = data["images_rgb_u8"]
    depth_confs = data["depth_confs"]
    ray_hw = (int(depths.shape[1]), int(depths.shape[2]))

    valid_masks = None
    if depth_confs is not None:
        base_valid = np.isfinite(depths) & (depths > 0.0)
        valid_masks = build_valid_pixel_mask(
            base_valid=base_valid,
            conf=depth_confs,
            colors_u8=images_rgb_u8,
            conf_threshold=conf_threshold,
            mask_black_bg=mask_black_bg,
            mask_white_bg=mask_white_bg,
        )
    elif mask_black_bg or mask_white_bg:
        valid_masks = build_valid_pixel_mask(
            base_valid=np.isfinite(depths) & (depths > 0.0),
            conf=np.ones_like(depths, dtype=np.float32),
            colors_u8=images_rgb_u8,
            conf_threshold=0.0,
            mask_black_bg=mask_black_bg,
            mask_white_bg=mask_white_bg,
        )

    output_dir, mesh_path = _resolve_outputs(args.output, args.input, args.mesh_filename)
    need_frames = (args.tsdf_upscale > 1) or (not args.no_bake_texture)
    frames_ctx = (
        resolve_fullres_frames(
            vggt_dir=args.input,
            filenames=filenames,
            intrinsics_vggt=data["intrinsics"],
            vggt_hw=ray_hw,
            video_path=args.video,
            video_fps=args.video_fps,
            prefer_orig=not args.no_orig_res,
        )
        if need_frames
        else contextlib.nullcontext((None, None, False))
    )

    with frames_ctx as (resolved_paths, intrinsics_resolved, used_orig):
        print(
            f"[50%] Fusing {depths.shape[0]} RGB-D frames ({ray_hw[1]}x{ray_hw[0]}) "
            f"with voxel_length={args.voxel_length}, tsdf_upscale={args.tsdf_upscale}, "
            f"depth_trunc={args.depth_trunc}, conf_threshold={conf_threshold}..."
        )
        mesh = fuse_tsdf_mesh(
            images_rgb_u8=images_rgb_u8,
            depths=depths,
            intrinsics=data["intrinsics"],
            extrinsics=data["extrinsics"],
            valid_masks=valid_masks,
            voxel_length=args.voxel_length,
            sdf_trunc=None if args.sdf_trunc <= 0 else args.sdf_trunc,
            depth_trunc=args.depth_trunc,
            weight_threshold=None if args.weight_threshold < 0 else args.weight_threshold,
            min_cluster_triangles=args.min_cluster_triangles,
            tsdf_upscale=args.tsdf_upscale,
            guide_image_paths=resolved_paths if used_orig else None,
            guide_intrinsics=intrinsics_resolved if used_orig else None,
            device=args.device,
        )

        save_tsdf_mesh(mesh, mesh_path)
        pct_mesh = 100 if args.no_bake_texture else 75
        print(
            f"[{pct_mesh}%] Saved colored TSDF mesh ({len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles) "
            f"to {mesh_path}"
        )

        if not args.no_bake_texture:
            depth_paths: list[Path] | None = None
            if not args.no_depth_check and (args.input / "depth").is_dir():
                stems = resolve_frame_stems(filenames)
                depth_paths = [args.input / "depth" / f"{s}.npy" for s in stems]

            res_desc = "original-res" if used_orig else "preprocessed"
            print(
                f"Baking {args.tex_size}x{args.tex_size} UV textures using "
                f"{len(resolved_paths)} {res_desc} RGB frames..."
            )
            verts, vnorms, tris, tri_uvs, tex_u8 = bake_multiview_texture(
                mesh=mesh,
                image_paths=resolved_paths,
                intrinsics_img=intrinsics_resolved,
                extrinsics=data["extrinsics"],
                intrinsics_ray=data["intrinsics"],
                ray_hw=ray_hw,
                depth_paths=depth_paths,
                tex_size=args.tex_size,
                gutter=args.tex_gutter,
                parallel_partitions=args.parallel_partitions,
                occ_eps=args.occ_eps,
                angle_power=args.angle_power,
                min_cos=args.min_cos,
                device=args.tex_device,
            )
            obj_p, mtl_p, tex_p, glb_p = export_textured_mesh(
                output_dir=output_dir,
                prefix=args.textured_prefix,
                verts=verts,
                vnorms=vnorms,
                tris=tris,
                tri_uvs=tri_uvs,
                tex_u8=tex_u8,
                export_glb=not args.no_glb,
            )
            print(
                f"[100%] Saved UV-textured mesh: {obj_p}, {mtl_p}, {tex_p}"
                + (f", {glb_p}" if glb_p else "")
            )


if __name__ == "__main__":
    main()
