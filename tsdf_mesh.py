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

    for stem in stems:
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
    block_resolution: int = 16,
    block_count: int = 200000,
    device: str = "CPU:0",
):
    """Fuse RGB-D frames into a colored Open3D TriangleMesh via sparse VoxelBlockGrid TSDF."""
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
    trunc_voxel_multiplier = float(sdf_trunc) / float(voxel_length)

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

    # Open3D's legacy ScalableTSDFVolume returns empty meshes on open3d 0.20.0 aarch64,
    # whereas t.geometry.VoxelBlockGrid performs sparse hashed TSDF integration reliably
    # with native float32 depth (depth_scale=1.0) and float32 RGB color channels.
    o3d_device = o3d.core.Device(device)
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=float(voxel_length),
        block_resolution=int(block_resolution),
        block_count=int(block_count),
        device=o3d_device,
    )

    valid_depth_samples = []
    for idx in range(num_frames):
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
            depth_frame = upsample_depth_jbu_frame(depth_frame, rgb_frame, rgb_hi)
            rgb_frame = rgb_hi

        color_frame = np.ascontiguousarray(rgb_frame.astype(np.float32) / 255.0)
        depth_t = o3d.t.geometry.Image(np.ascontiguousarray(depth_frame)).to(o3d_device)
        color_t = o3d.t.geometry.Image(color_frame).to(o3d_device)
        K_t = o3d.core.Tensor(np.asarray(intrinsics_tsdf[idx], dtype=np.float64), device=o3d.core.Device("CPU:0"))
        ext_t = o3d.core.Tensor(_to_extrinsic_4x4(extrinsics[idx]), device=o3d.core.Device("CPU:0"))

        frustum_coords = vbg.compute_unique_block_coordinates(
            depth_t,
            K_t,
            ext_t,
            depth_scale=1.0,
            depth_max=float(depth_trunc),
            trunc_voxel_multiplier=trunc_voxel_multiplier,
        )
        if len(frustum_coords) == 0:
            continue

        vbg.integrate(
            frustum_coords,
            depth_t,
            color_t,
            K_t,
            ext_t,
            depth_scale=1.0,
            depth_max=float(depth_trunc),
            trunc_voxel_multiplier=trunc_voxel_multiplier,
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

    tensor_mesh = vbg.extract_triangle_mesh(weight_threshold=float(weight_threshold))
    mesh = tensor_mesh.to_legacy()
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
        default="CPU:0",
        help="Open3D tensor device for TSDF fusion (default: CPU:0).",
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
            f"Fusing {depths.shape[0]} RGB-D frames ({ray_hw[1]}x{ray_hw[0]}) "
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
        print(
            f"Saved colored TSDF mesh ({len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles) "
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
                f"Saved UV-textured mesh: {obj_p}, {mtl_p}, {tex_p}"
                + (f", {glb_p}" if glb_p else "")
            )


if __name__ == "__main__":
    main()
