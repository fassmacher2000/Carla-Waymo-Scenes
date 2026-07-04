"""
CARLA → Waymo-style LiDAR dataparser for Street-Gaussians

This script:
- loads CARLA LiDAR .ply files
- transforms points into vehicle frame
- projects points into cameras (Waymo-style: up to 2 cameras per point)
- saves Waymo-compatible pointcloud.npz

Expected output:
  pointcloud.npz
    ├── pointcloud: dict[int, (N,3)]
    └── camera_projection: dict[int, (N,6)]  int16
"""

from pathlib import Path
import numpy as np
import open3d as o3d
from tqdm import tqdm
import math

# ============================================================
# CONFIGURATION (ADAPT TO YOUR SETUP)
# ============================================================



LIDAR_NAMES = [
    "TOP",
    "FRONT",
    "REAR",
    "SIDE_LEFT",
    "SIDE_RIGHT",
]

WAYMO_CAM_IDS = {
    "FRONT": 0,
    "FRONT_LEFT": 1,
    "FRONT_RIGHT": 2,
    "SIDE_LEFT": 3,
    "SIDE_RIGHT": 4,
}



# ============================================================
# CAMERA / LIDAR CALIBRATION HELPERS
# ============================================================

def carla_camera_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """
    CARLA uses horizontal FOV. Square pixels => fx == fy.
    Returns K (3x3).
    """
    fov_rad = math.radians(fov_deg)
    fx = width / (2 * math.tan(fov_rad / 2))
    fy = fx
    cx = width / 2
    cy = height / 2
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float64)

def load_extrinsic_from_file(path: Path) -> np.ndarray:
    """
    Load a 4x4 extrinsic matrix saved as plain text (one row per line).
    """
    T = np.loadtxt(path, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {T.shape} from {path}")
    return T

# ============================================================
# BUILD CAMERA DICT (EDIT PATHS/RESOLUTIONS IF NEEDED)
# ============================================================


### TODO: Kommentar changen
def load_T_cv_opencv(camera_extrinsic_file: Path) -> np.ndarray:
    """
    Your saved camera extrinsics are T_vc (camera -> vehicle) in CARLA camera axes.
    We need T_cv (vehicle -> camera) in OpenCV camera axes for projection.

    T_cv_opencv = T_carla_to_cv @ inv(T_vc)
    """
    T_vc = load_extrinsic_from_file(camera_extrinsic_file)
    return T_carla_to_cv @ np.linalg.inv(T_vc)


R_carla_to_opencv = np.array([
        [0,  1,  0],
        [0,  0, -1],
        [1,  0,  0],
    ], dtype=np.float64)
T_carla_to_cv = np.eye(4, dtype=np.float64)
T_carla_to_cv[:3, :3] = R_carla_to_opencv


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def load_ply_xyz(path: Path) -> np.ndarray:
    """Load a .ply LiDAR file as (N,3) XYZ."""
    pcd = o3d.io.read_point_cloud(str(path))
    return np.asarray(pcd.points, dtype=np.float64)

def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform to (N,3) points."""
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=pts.dtype)])
    return (T @ pts_h.T).T[:, :3]

# ============================================================
# MAIN DATAPARSER
# ============================================================

def run_dataparser(T_vs_lidar, cameras, lidar_root: Path, save_path: Path):
    
    frame_ids = range(0, 199)
    # CARLA camera frame -> OpenCV camera frame (X right, Y down, Z forward)
    
    pts_3d_all = {}
    pts_2d_all = {}

    for frame_id in tqdm(frame_ids, desc="Processing LiDAR frames"):
        frame_pts_vehicle = []
        frame_proj = []

        for lidar_name in LIDAR_NAMES:
            ply_path = lidar_root / lidar_name / f"{frame_id:06d}.ply"
            if not ply_path.exists():
                raise FileNotFoundError(f"Missing LiDAR frame: {ply_path}")

            pts_l = load_ply_xyz(ply_path)  # lidar frame
            pts_v = transform_points(T_vs_lidar[lidar_name], pts_l)  # vehicle frame
            N = len(pts_v)

            proj = np.full((N, 6), -1, dtype=np.int16)

            # For each camera: compute projections and fill slot0/slot1 PER POINT
            for cam_name, cam in cameras.items():
                cam_id = WAYMO_CAM_IDS[cam_name]

                # vehicle -> camera(OpenCV) (since T_cv already includes CARLA->OpenCV axis conversion)
                pts_cam = transform_points(cam["T_cv"], pts_v)

                # z-forward in OpenCV cam frame
                z = pts_cam[:, 2]
                valid = z > 0
                if not np.any(valid):
                    continue

                pts_cam_v = pts_cam[valid]

                uvw = (cam["K"] @ pts_cam_v.T).T
                uv = uvw[:, :2] / uvw[:, 2:3]

                inside = (
                    (uv[:, 0] >= 0) & (uv[:, 0] < cam["W"]) &
                    (uv[:, 1] >= 0) & (uv[:, 1] < cam["H"])
                )
                if not np.any(inside):
                    continue

                # Map back to original indices (IMPORTANT: correct index alignment)
                idx_all = np.where(valid)[0]        # indices into original points
                idx = idx_all[inside]               # those that are inside image

                u = np.round(uv[inside, 0]).astype(np.int16)
                v = np.round(uv[inside, 1]).astype(np.int16)

                # Fill first available slot per point
                s0 = proj[idx, 0] == -1
                if np.any(s0):
                    idx0 = idx[s0]
                    proj[idx0, 0] = cam_id
                    proj[idx0, 1] = u[s0]
                    proj[idx0, 2] = v[s0]

                s1 = (~s0) & (proj[idx, 3] == -1)
                if np.any(s1):
                    idx1 = idx[s1]
                    proj[idx1, 3] = cam_id
                    proj[idx1, 4] = u[s1]
                    proj[idx1, 5] = v[s1]

            frame_pts_vehicle.append(pts_v)
            frame_proj.append(proj)

        pts_3d_all[frame_id] = np.concatenate(frame_pts_vehicle, axis=0)
        pts_2d_all[frame_id] = np.concatenate(frame_proj, axis=0)

    np.savez_compressed(
        save_path,
        pointcloud=pts_3d_all,
        camera_projection=pts_2d_all,
    )

# ============================================================
# ENTRY POINT
# ============================================================
"""
if __name__ == "__main__":
    run_dataparser(
        lidar_root=LIDAR_ROOT,
        frame_ids=FRAME_IDS,
        save_path=OUTPUT_PATH,
    )
    print(f"Saved: {OUTPUT_PATH.resolve()}")
    """
