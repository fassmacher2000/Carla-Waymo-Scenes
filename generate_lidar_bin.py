### Geforderte bin shape herausfinden
"""import numpy as np

#("/media/raid/leonie/data/waymo/processed/training/115/lidar/000.bin", dtype=np.float32)

import os

file = "/media/raid/leonie/data/waymo/processed/training/115/lidar/100.bin"

size_bytes = os.path.getsize(file)
print("Size in bytes:", size_bytes)

num_floats = size_bytes // 4
print("Total float32 values:", num_floats)

for k in range(3, 20):
    if num_floats % k == 0:
        print("Possible feature count:", k)

import numpy as np
file = "/media/raid/leonie/data/waymo/processed/training/115/lidar/100.bin"
#file = "/media/raid/leonie/114/lidar/100.bin"
points = np.fromfile(file, dtype=np.float32)
points = points.reshape(-1, 10)

print(points.shape)
print(points[:3])

for i in range(10):
    print(i, points[:, i].min(), points[:, i].max())

print(np.percentile(points[:,7], [50, 90, 99]))"""
import open3d as o3d
import numpy as np
from plyfile import PlyData
import os 
import json

### Load lidar extrinsics
def transform_points(T_vl, xyz):
    xyz_h = np.hstack([xyz, np.ones((xyz.shape[0],1))])
    xyz_v = (T_vl @ xyz_h.T).T[:, :3]
    return xyz_v


def load_extrinsic(path):
    T = np.loadtxt(path)
    print("Loaded lidar extrinsics from " + str(path))
    assert T.shape == (4, 4)
    return T.astype(np.float64)

### das mache ich, weil die anderen extrinsic files alle nur die identity matrix enthalten
def load_waymo_calib(path):
    with open(path, "r") as f:
        return json.load(f)

def get_T_vs(calib, lidar_name):
    # expects names like "TOP", "FRONT", ...
    row_major_16 = calib["lidars"][lidar_name]["extrinsic_T_vehicle_from_sensor"]["row_major_16"]
    return np.array(row_major_16, dtype=np.float64).reshape(4, 4)

def waymo_Tvs_to_carla(T_vs):
    """
    Convert Waymo T_vehicle<-sensor (Waymo basis: x fwd, y left, z up)
    to CARLA basis (x fwd, y right, z up) by flipping Y in both frames.
    """
    M = np.diag([1.0, -1.0, 1.0])
    T = np.array(T_vs, dtype=np.float64)
    R = T[:3,:3]
    t = T[:3, 3]

    R_c = M @ R @ M
    t_c = M @ t

    T_c = np.eye(4, dtype=np.float64)
    T_c[:3,:3] = R_c
    T_c[:3, 3] = t_c
    return T_c

### Load .ply
### aktuell nur die bin laden, weil die hoffentlich alle Infos enthält

def load_ply(path):
    """
    Loads LiDAR data from either:
    - .bin  (N x 4 float32: x,y,z,intensity)
    - .ply  (xyz only; intensity synthesized)
    Returns:
        xyz: (N,3) float32
        intensity: (N,1) float32
    """
    path = str(path)

    if path.endswith(".bin"):
        pts = np.fromfile(path, dtype=np.float32)
        #print("bin file")
        if pts.size % 4 != 0:
            raise ValueError(f"Invalid bin file (not divisible by 4): {path}")

        pts = pts.reshape(-1, 4)
        xyz = pts[:, :3]
        intensity = pts[:, 3:4]

        return xyz.astype(np.float32), intensity.astype(np.float32)

    elif path.endswith(".ply"):
        ply = PlyData.read(path)
        vertex = ply['vertex'].data

        xyz = np.vstack([
            vertex['x'],
            vertex['y'],
            vertex['z']
        ]).T.astype(np.float32)

        # CARLA ply does NOT contain intensity
        intensity = np.ones((xyz.shape[0], 1), dtype=np.float32)

        return xyz, intensity

    else:
        raise ValueError(f"Unsupported file type: {path}")

def generate_lidar_bin(input_dir, output_dir):
    num_frames = 199
    lidar_list = ["FRONT", "REAR", "SIDE_LEFT", "SIDE_RIGHT", "TOP"]
    #input_dir = "/media/raid/leonie/002_sorted/lidar"
    """
    T_vl = {
        
        "FRONT": load_extrinsic("extrinsics_lidar/FRONT.txt"),
        "REAR": load_extrinsic("extrinsics_lidar/REAR.txt"),
        "SIDE_LEFT": load_extrinsic("extrinsics_lidar/SIDE_LEFT.txt"),
        "SIDE_RIGHT": load_extrinsic("extrinsics_lidar/SIDE_RIGHT.txt"),
        "TOP": load_extrinsic("extrinsics_lidar/TOP.txt")
    }
    """
    calib = load_waymo_calib("segment-waymo_lidar_calib.json")

    T_vl = {}

    for name in lidar_list:
        #T_vs_waymo = get_T_vs(calib, name)            # load from JSON
        #T_vs_carla = waymo_Tvs_to_carla(T_vs_waymo)  # convert basis
        #T_vl[name] = T_vs_carla
        T_vl[name] = get_T_vs(calib, name)


    #output_dir = "/media/raid/leonie/002_sorted/waymo_style_lidar"
    os.makedirs(output_dir, exist_ok=True)
    #for k, T in T_vl.items():
        #print(k, T[:3,3])

    for frame in range(0, num_frames):

        all_points_this_frame = []

        for lidar_name in lidar_list:

            bin_path = f"{input_dir}/{lidar_name}/{frame:06d}.bin"
            xyz_sensor, intensity = load_ply(bin_path)


            xyz_vehicle = transform_points(T_vl[lidar_name], xyz_sensor)
            xyz_vehicle[:, 1] *= -1 # y flip

            origin = T_vl[lidar_name][:3, 3].copy()
            origin[1] *= -1  # must flip Y as well

            origins = np.tile(origin, (xyz_vehicle.shape[0], 1))

            # --- Ground label (simple height threshold) ---
            ground = (xyz_vehicle[:, 2] < -1.5).astype(np.float32).reshape(-1, 1)

            # --- Elongation (CARLA does not provide it) ---
            elongation = np.zeros((xyz_vehicle.shape[0], 1), dtype=np.float32)

            # --- Laser ID ---
            laser_id_map = {
                "TOP": 0,
                "FRONT": 1,
                "SIDE_LEFT": 2,
                "SIDE_RIGHT": 3,
                "REAR": 4,
            }

            laser_id = np.full(
                (xyz_vehicle.shape[0], 1),
                laser_id_map[lidar_name],
                dtype=np.float32
            )

            points_10 = np.concatenate([
                origins,
                xyz_vehicle,
                ground,
                intensity,
                elongation,
                laser_id
            ], axis=1).astype(np.float32)

            all_points_this_frame.append(points_10)

        frame_points = np.vstack(all_points_this_frame)
        out_path = f"{output_dir}/{frame:03d}.bin"
        frame_points.tofile(out_path)
        if frame == 0:
            pts = np.fromfile(out_path, dtype=np.float32).reshape(-1, 10)
            #print("Saved shape:", pts.shape)
            #print("Laser IDs:", np.unique(pts[:,9]))
            #print("Origin sample:", pts[:5, :3])
            #print("XYZ range:",
            #    pts[:,3].min(), pts[:,3].max(),
            #    pts[:,4].min(), pts[:,4].max(),
            #    pts[:,5].min(), pts[:,5].max())

