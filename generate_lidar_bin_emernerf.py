import numpy as np
import os
import json
from pathlib import Path


def transform_points(T_vl, xyz):
    xyz_h = np.hstack([xyz, np.ones((xyz.shape[0], 1), dtype=xyz.dtype)])
    xyz_v = (T_vl @ xyz_h.T).T[:, :3]
    return xyz_v


def load_waymo_calib(path):
    with open(path, "r") as f:
        return json.load(f)


def get_T_vs(calib, lidar_name):
    row_major_16 = calib["lidars"][lidar_name]["extrinsic_T_vehicle_from_sensor"]["row_major_16"]
    return np.array(row_major_16, dtype=np.float64).reshape(4, 4)


def load_bin_xyzi(path):
    pts = np.fromfile(path, dtype=np.float32)
    if pts.size % 4 != 0:
        raise ValueError(f"Invalid .bin file: {path}, total floats={pts.size} not divisible by 4")
    pts = pts.reshape(-1, 4)
    xyz = pts[:, :3].astype(np.float32)
    intensity = pts[:, 3:4].astype(np.float32)
    return xyz, intensity


def generate_emernerf_lidar_bin(
    input_dir,
    output_dir,
    calib_json,
    num_frames=199,
):
    lidar_list = ["FRONT", "REAR", "SIDE_LEFT", "SIDE_RIGHT", "TOP"]

    laser_id_map = {
        "TOP": 0,
        "FRONT": 1,
        "SIDE_LEFT": 2,
        "SIDE_RIGHT": 3,
        "REAR": 4,
    }

    calib = load_waymo_calib(calib_json)
    T_vl = {name: get_T_vs(calib, name) for name in lidar_list}

    os.makedirs(output_dir, exist_ok=True)

    for frame in range(num_frames):
        all_points_this_frame = []

        for lidar_name in lidar_list:
            bin_path = os.path.join(input_dir, lidar_name, f"{frame:06d}.bin")
            xyz_sensor, intensity = load_bin_xyzi(bin_path)

            # sensor -> vehicle
            xyz_vehicle = transform_points(T_vl[lidar_name], xyz_sensor)

            # CARLA -> Waymo axis conversion:
            # CARLA: x forward, y right, z up
            # Waymo: x forward, y left, z up
            xyz_vehicle[:, 1] *= -1.0

            origin = T_vl[lidar_name][:3, 3].astype(np.float32).copy()
            origin[1] *= -1.0
            origins = np.tile(origin[None, :], (xyz_vehicle.shape[0], 1)).astype(np.float32)

            # If no GT scene flow is available, fill zeros
            flow_xyz = np.zeros((xyz_vehicle.shape[0], 3), dtype=np.float32)
            flow_class = np.zeros((xyz_vehicle.shape[0], 1), dtype=np.float32)

            # Simple placeholder ground label
            ground = (xyz_vehicle[:, 2] < -1.5).astype(np.float32).reshape(-1, 1)

            # CARLA does not provide elongation
            elongation = np.zeros((xyz_vehicle.shape[0], 1), dtype=np.float32)

            laser_id = np.full(
                (xyz_vehicle.shape[0], 1),
                laser_id_map[lidar_name],
                dtype=np.float32
            )

            points_14 = np.concatenate([
                origins,        # 0:3
                xyz_vehicle,    # 3:6
                flow_xyz,       # 6:9
                flow_class,     # 9:10
                ground,         # 10:11
                intensity,      # 11:12
                elongation,     # 12:13
                laser_id,       # 13:14
            ], axis=1).astype(np.float32)

            all_points_this_frame.append(points_14)

        frame_points = np.vstack(all_points_this_frame).astype(np.float32)
        out_path = os.path.join(output_dir, f"{frame:03d}.bin")
        frame_points.tofile(out_path)

        if frame == 0:
            pts = np.fromfile(out_path, dtype=np.float32).reshape(-1, 14)
            """
            print("Saved:", out_path)
            print("Shape:", pts.shape)
            print("Feature dim:", pts.shape[1])
            print("Laser IDs:", np.unique(pts[:, 13]))
            print("Origin sample:\n", pts[:5, :3])
            print("XYZ range:",
                  pts[:, 3].min(), pts[:, 3].max(),
                  pts[:, 4].min(), pts[:, 4].max(),
                  pts[:, 5].min(), pts[:, 5].max())"""