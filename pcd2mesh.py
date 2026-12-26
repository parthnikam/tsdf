"""Convert a .pcd (or .ply) point cloud file directly into a .ply triangle mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def _auto_voxel_size(pcd: o3d.geometry.PointCloud, target_max_points: int = 2_000_000) -> float:
    """Choose a safe voxel downsample size only when the point cloud exceeds target_max_points."""
    n = len(pcd.points)
    if n <= target_max_points:
        return 0.0
    bbox = pcd.get_axis_aligned_bounding_box()
    extent = np.maximum(bbox.get_extent(), 1e-3)
    # Estimate surface area ~ 2*(xy + yz + xz) / 3 to pick a voxel size near target_max_points.
    area = float(extent[0] * extent[1] + 0.5 * (extent[0] + extent[1]) * extent[2])
    voxel = max(0.05, float(np.sqrt(area / float(target_max_points))))
    return round(voxel, 3)


def _estimate_median_spacing(pcd: o3d.geometry.PointCloud, sample_n: int = 20000) -> float:
    """Estimate typical nearest-neighbor point spacing in the point cloud."""
    pts = np.asarray(pcd.points)
    if len(pts) < 2:
        return 0.1
    if len(pts) > sample_n:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pts), size=sample_n, replace=False)
        sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[idx]))
        tree = o3d.geometry.KDTreeFlann(pcd)
        dists = []
        for p in np.asarray(sub.points):
            _, _, d2 = tree.search_knn_vector_3d(p, 2)
            if len(d2) == 2 and d2[1] > 0:
                dists.append(np.sqrt(d2[1]))
    else:
        dists = list(pcd.compute_nearest_neighbor_distance())
    if not dists:
        return 0.1
    return float(np.median(dists))


def _prepare_normals(
    pcd: o3d.geometry.PointCloud,
    spacing: float,
    orient: str,
) -> None:
    """Ensure normals exist and are oriented according to the requested strategy."""
    if not pcd.has_normals():
        radius = max(0.05, spacing * 4.5)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))

    if orient == "none":
        return
    if orient == "z_up":
        pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))
    elif orient == "center":
        center = pcd.get_center()
        center[2] += max(2.0, float(pcd.get_axis_aligned_bounding_box().get_extent()[2]) * 0.5)
        pcd.orient_normals_towards_camera_location(center)
    elif orient == "tangent":
        pcd.orient_normals_consistent_tangent_plane(10)


def convert_pcd_to_mesh(
    pcd: o3d.geometry.PointCloud,
    method: str = "bpa",
    voxel_size: float = -1.0,
    orient: str = "z_up",
    radii: list[float] | None = None,
    poisson_depth: int = 10,
    poisson_threads: int = 1,
    density_quantile: float = 0.05,
    max_point_dist: float = -1.0,
    alpha: float = 0.5,
    min_cluster_triangles: int = 0,
) -> o3d.geometry.TriangleMesh:
    """Reconstruct a triangle mesh from a point cloud using BPA, Poisson, or Alpha Shapes."""
    if len(pcd.points) == 0:
        raise ValueError("Input point cloud is empty.")

    eff_voxel = _auto_voxel_size(pcd) if voxel_size < 0 else float(voxel_size)
    if eff_voxel > 0.0:
        print(f"Voxel-downsampling {len(pcd.points):,} points at voxel_size={eff_voxel:.3f}...")
        pcd = pcd.voxel_down_sample(eff_voxel)
        print(f"Downsampled point count: {len(pcd.points):,}")

    spacing = _estimate_median_spacing(pcd)
    print(f"Estimated median point spacing: {spacing:.4f} m")

    if method in ("bpa", "poisson"):
        print(f"Estimating and orienting normals (mode={orient})...")
        _prepare_normals(pcd, spacing=spacing, orient=orient)

    if method == "bpa":
        if radii:
            ball_radii = [float(r) for r in radii]
        else:
            ball_radii = [round(spacing * m, 4) for m in (1.4, 2.8, 5.6)]
        print(f"Running Ball Pivoting with radii={ball_radii}...")
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd, o3d.utility.DoubleVector(ball_radii)
        )
    elif method == "poisson":
        print(
            f"Running Screened Poisson reconstruction (depth={poisson_depth}, n_threads={poisson_threads})..."
        )
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=int(poisson_depth), n_threads=int(poisson_threads)
        )
        densities_np = np.asarray(densities)
        remove_mask = np.zeros(len(mesh.vertices), dtype=bool)
        if density_quantile > 0.0 and len(densities_np) == len(mesh.vertices):
            thresh = float(np.quantile(densities_np, density_quantile))
            remove_mask |= densities_np < thresh

        dist_thresh = max(0.5, spacing * 6.0) if max_point_dist < 0 else float(max_point_dist)
        if dist_thresh > 0.0 and len(mesh.vertices) > 0:
            from scipy.spatial import cKDTree

            tree = cKDTree(np.asarray(pcd.points))
            dists, _ = tree.query(np.asarray(mesh.vertices), workers=-1)
            remove_mask |= dists > dist_thresh

        if remove_mask.any():
            mesh.remove_vertices_by_mask(remove_mask)
    elif method == "alpha":
        eff_alpha = float(alpha) if alpha > 0 else max(0.05, spacing * 3.0)
        print(f"Running Alpha Shape reconstruction (alpha={eff_alpha:.4f})...")
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, eff_alpha)
    else:
        raise ValueError(f"Unknown reconstruction method: {method}")

    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if min_cluster_triangles > 0 and len(mesh.triangles) > 0:
        clusters, counts, _ = mesh.cluster_connected_triangles()
        clusters_np = np.asarray(clusters)
        counts_np = np.asarray(counts)
        remove_mask = counts_np[clusters_np] < int(min_cluster_triangles)
        if remove_mask.any() and not remove_mask.all():
            mesh.remove_triangles_by_mask(remove_mask)
            mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > 0:
        mesh.compute_vertex_normals()
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a .pcd point cloud into a .ply triangle mesh.")
    parser.add_argument("pos_input", nargs="?", type=Path, help="Input .pcd (or .ply) point cloud.")
    parser.add_argument("pos_output", nargs="?", type=Path, help="Output .ply mesh path.")
    parser.add_argument("-i", "--input", type=Path, default=None, help="Input .pcd file path.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output .ply mesh path.")
    parser.add_argument(
        "--method",
        choices=("bpa", "poisson", "alpha"),
        default="bpa",
        help="Surface reconstruction method (default: bpa).",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=-1.0,
        help="Voxel downsample size in meters (-1 auto-downsamples clouds >2M pts; 0 disables).",
    )
    parser.add_argument(
        "--orient",
        choices=("z_up", "center", "tangent", "none"),
        default="z_up",
        help="Normal orientation mode (default: z_up).",
    )
    parser.add_argument(
        "--radii",
        type=float,
        nargs="+",
        default=None,
        help="Explicit Ball Pivoting radii in meters (auto-derived from spacing if omitted).",
    )
    parser.add_argument("--poisson_depth", type=int, default=10, help="Octree depth for Poisson mode.")
    parser.add_argument(
        "--poisson_threads",
        type=int,
        default=1,
        help="Threads for Open3D PoissonRecon (default: 1 avoids aarch64 FEMTree crash).",
    )
    parser.add_argument(
        "--density_quantile",
        type=float,
        default=0.05,
        help="Low-density trim quantile for Poisson mode (default: 0.05).",
    )
    parser.add_argument(
        "--max_dist",
        type=float,
        default=-1.0,
        help="Max distance (m) from input points to keep Poisson vertices (-1 auto, 0 disables).",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="Alpha radius for Alpha Shape mode.")
    parser.add_argument(
        "--min_cluster_triangles",
        type=int,
        default=0,
        help="Remove disconnected triangle clusters smaller than this threshold (0 disables).",
    )
    parser.add_argument("--ascii", action="store_true", help="Write ASCII .ply instead of binary.")
    args = parser.parse_args()

    in_path = args.input or args.pos_input
    if in_path is None:
        parser.error("Provide an input .pcd path (positional or --input).")
    if not in_path.is_file():
        raise FileNotFoundError(f"Input point cloud not found: {in_path}")

    out_path = args.output or args.pos_output or in_path.with_name(f"{in_path.stem}_mesh.ply")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading point cloud: {in_path}")
    pcd = o3d.io.read_point_cloud(str(in_path))
    print(f"Loaded {len(pcd.points):,} points (has_colors={pcd.has_colors()}, has_normals={pcd.has_normals()})")

    mesh = convert_pcd_to_mesh(
        pcd=pcd,
        method=args.method,
        voxel_size=args.voxel_size,
        orient=args.orient,
        radii=args.radii,
        poisson_depth=args.poisson_depth,
        poisson_threads=args.poisson_threads,
        density_quantile=args.density_quantile,
        max_point_dist=args.max_dist,
        alpha=args.alpha,
        min_cluster_triangles=args.min_cluster_triangles,
    )
    if len(mesh.triangles) == 0:
        raise RuntimeError("Mesh reconstruction produced 0 triangles. Try larger --radii or --method alpha.")

    ok = o3d.io.write_triangle_mesh(
        str(out_path),
        mesh,
        write_ascii=bool(args.ascii),
        write_vertex_colors=mesh.has_vertex_colors(),
    )
    if not ok:
        raise RuntimeError(f"Failed to write output mesh: {out_path}")

    print(
        f"Saved mesh ({len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles) to {out_path}"
    )


if __name__ == "__main__":
    main()
