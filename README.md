# Volumetric TSDF Fusion of Multiple Depth Maps

**Update**: a python version of this code with both CPU/GPU support can be found [here](https://github.com/andyzeng/tsdf-fusion-python).

![Teaser](teaser.jpg?raw=true)

CUDA/C++ code to fuse multiple registered depth maps into a projective truncated signed distance function (TSDF) voxel volume, which can then be used to create high quality 3D surface meshes and point clouds. Tested on Ubuntu 14.04 and 16.04.

Looking for an older version? See [here](old-version).

## Change Log
* **Nov. 1, 2017.** Bug fix: `tsdf2mesh.m` now properly generates a mesh in camera coordinates instead of voxel coordinates.
* **Oct. 30, 2017.** Notice: changed default weight threshold for `SaveVoxelGrid2SurfacePointCloud` in demo code to enable creating point cloud visualizations with only one depth frame.
* **Aug. 30, 2017.** Bug fix: remove deprecated offsets from surface distance compute during integration.

## Requirements
 * NVIDA GPU with [CUDA](https://developer.nvidia.com/cuda-downloads) support
 * [OpenCV](http://opencv.org/) (tested with OpenCV 2.4.11)

## Demo
This demo fuses 50 registered depth maps from directory `data/rgbd-frames` into a projective TSDF voxel volume, and creates a 3D surface point cloud `tsdf.ply`, which can be visualized with a 3D viewer like [Meshlab](http://www.meshlab.net/).

**Note**: Input depth maps should be saved in format: 16-bit PNG, depth in millimeters.

```shell
./compile.sh # compiles demo executable
./demo # 3D point cloud saved to tsdf.ply and voxel grid saved to tsdf.bin
```

[Optional] This demo also saves the computed voxel volume into a binary file `tsdf.bin`. Run the following script in Matlab to create a 3D surface mesh `mesh.ply`, which can be visualized with [Meshlab](http://www.meshlab.net/).

```matlab
tsdf2mesh; % 3D mesh saved to mesh.ply
```

## Seen in
 * [3DMatch: Learning Local Geometric Descriptors from RGB-D Reconstructions (CVPR 2017)](http://3dmatch.cs.princeton.edu/)
 * [Semantic Scene Completion from a Single Depth Image (CVPR 2017)](http://sscnet.cs.princeton.edu/)
 * [Deep Sliding Shapes for Amodal 3D Object Detection in RGB-D Images (CVPR 2016)](http://dss.cs.princeton.edu/)

## References
 * [A Volumetric Method for Building Complex Models from Range Images (SIGGRAPH 1996)](https://graphics.stanford.edu/papers/volrange/volrange.pdf)
 * [KinectFusion: Real-Time Dense Surface Mapping and Tracking (ISMAR 2011)](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ismar2011.pdf)
 * [Scene Coordinate Regression Forests for Camera Relocalization in RGB-D Images (CVPR 2013)](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/RelocForests.pdf)

### Citing

This repository is a part of [3DMatch Toolbox](https://github.com/andyzeng/3dmatch-toolbox). If you find this code useful in your work, please consider citing:

```
@inproceedings{zeng20163dmatch, 
    title={3DMatch: Learning Local Geometric Descriptors from RGB-D Reconstructions}, 
    author={Zeng, Andy and Song, Shuran and Nie{\ss}ner, Matthias and Fisher, Matthew and Xiao, Jianxiong and Funkhouser, Thomas}, 
    booktitle={CVPR}, 
    year={2017} 
}
```

---

## Local VGGT TSDF Reconstruction & Automatic UV Texture Baking (`tsdf_mesh.py`)

`tsdf_mesh.py` fuses RGB-D predictions exported by `../vggt/export_pcd.py` into a vertex-colored TSDF triangle mesh and **automatically** unwraps + bakes a `4096x4096` multi-view UV texture atlas (sharing core video, camera, and GPU UV-baking utilities in `../pipeline_utils.py`).

### Pipeline Details
- Uses `o3d.t.geometry.VoxelBlockGrid` (`float32` depth with `depth_scale=1.0`, `float32` RGB in `[0, 1]`), avoiding an `open3d 0.20.0` `aarch64` bug where legacy `ScalableTSDFVolume` produces `0`-vertex meshes.
- Reads `source_meta.json` automatically to extract transient full-resolution source frames (without persisting `images_orig/`) and honors `conf_threshold` when `--conf_threshold` is omitted.
- Applies CUDA 2× edge-guided joint bilateral depth upsampling (`--tsdf_upscale 2`) before volumetric integration (`--voxel_length 0.0025`, `--depth_trunc 2.5`).
- Automatically runs UV unwrapping (`compute_uvatlas`), CUDA UV rasterization, BVH ray occlusion checking (`o3d.t.geometry.RaycastingScene`), VGGT depth consistency checking, cosine/distance multi-view blending, gutter dilation, and exports both `mesh.ply` and `textured_mesh.{obj,mtl,png,glb}` (disable with `--no_bake_texture`).

### Command (`lakeside_house`)

```bash
cd /home/cv/Public/ceam/tsdf
python3 tsdf_mesh.py \
  --input /home/cv/Downloads/videos/lakeside_house/vggt_out \
  --output /home/cv/Downloads/videos/lakeside_house/tsdf_out
```

Optional overrides:
- `--voxel_length 0.004 --tsdf_upscale 1`: faster/coarser mesh
- `--no_bake_texture`: output `mesh.ply` only
- `--no_orig_res`: use `518`-px preprocessed RGB instead of transient original-resolution video frames
- `--video <path> --video_fps <fps>`: override source video/image folder recorded in `source_meta.json`

### Observed Output (`/home/cv/Downloads/videos/lakeside_house/tsdf_out`, `3m5s`)
- `mesh.ply` (`98M`): `1,347,062` vertices, `2,601,281` triangles (`voxel_length=0.0025`, `tsdf_upscale=2` -> `1036x644`, `depth_trunc=2.5`)
- `textured_mesh.glb` (`98M`), `textured_mesh.obj` (`290M`), `textured_mesh.mtl`, `textured_mesh.png` (`21M`): `4096x4096` UV atlas (`14,266` charts, `9,178,761` covered texels, `88.0%` multi-view projected, `1,544,006` seam-split vertices, `2,600,554` faces)

---

## Global LiDAR + Stereo Hybrid TSDF & UV Texture Baking (`lidar_stereo_mesh.py`)

`lidar_stereo_mesh.py` fuses an existing global LiDAR `.pcd` map (`GlobalMap.pcd`) with timestamped left/right camera images, URDF link transforms (`rover.urdf`), IMU/GPS, and raw LiDAR scans to extract a surface mesh and multi-view UV texture atlas.

### Pipeline Details
- **Trajectory Localization**: Reads `rover.urdf` (`livox_frame`, `imu_link`, `zedxone_camera_link`) and tracks 6-DoF `T_map_base` poses at each synced stereo timestamp via IMU gyro prediction + multi-scale Point-to-Plane ICP of `livox/lidar/*.pcd` scans against `GlobalMap.pcd` (cached to `trajectory_poses.npz`).
- **Automatic Camera 6-DoF Extraction**: Reads `camera_info.yaml` (or `.npz` fallback) and solves `T_base_cam_left` and `T_base_cam_right` via Hand-Eye (`AX = XB`) Wahba SVD over SIFT Essential Matrix motions + stereo relative pose + stereo-to-LiDAR metric baseline recovery, writing diagnostic `calib_overlay_{left,right}.jpg`.
- **URDF & Cart Body Masking**: Automatically uses per-frame `zed_left/cart_mask` and `zed_right/cart_mask` (inverted so the static cart body/wheels are excluded from TSDF coloring and UV texture baking), or falls back to projecting the 3D rover bounding volume from `rover.urdf` when `cart_mask/` is absent.
- **Hybrid LiDAR + Stereo TSDF & UV Baking**: Renders range-adaptive LiDAR depth from `GlobalMap.pcd`, refines/fills near-field gaps with rectified `StereoSGBM` depth, integrates into `_SparseTSDFVolume`, saves `mesh.ply`, decimates a UV copy (`--max_tex_triangles`), and exports `textured_mesh.{obj,mtl,png,glb}`.

### Command

```bash
cd /home/cv/Public/ceam/tsdf
python3 lidar_stereo_mesh.py \
  --input /home/cv/Downloads/NewData/extracted \
  --output /home/cv/Downloads/NewData/extracted/tsdf_hybrid
```

Useful options:
- `--max_frames 80 --tex_size 2048`: quick subset test
- `--frame_step 2 --voxel_length 0.12`: adjust frame stride and voxel resolution
- `--stereo_baseline <meters>`: override auto-estimated stereo baseline
- `--no_stereo`: render depth strictly from `GlobalMap.pcd` without StereoSGBM merging
- `--no_bake_texture`: save `mesh.ply` only
