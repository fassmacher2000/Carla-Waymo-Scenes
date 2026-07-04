### Dataparser für street gaussian
### Will ich die Pfade aus der Config übernehmen?
### Was hier geschehen muss:
### Voraussetzung: Alle Daten wurden generiert: 5 Kameras, 5 Skymasks, 5 Lidar , Lidar Extrinsics, Ego Posen für jeden Frame, Kamera Intrinsics und Extrinsics je einmal pro Kamera
### Außerdem: Skymasks mit Dino und street-gaussian generieren, sky_masks kombinieren
### Danach: Lidar depth maps mit "generate_lidar_depth.py" in street-gaussian generieren
from pathlib import Path
from collections import defaultdict
import shutil
from rename_sensor_data import rename_sensor_data
from preprocess_ego_pose import preprocess_ego_pose
from generate_timestamps import generate_timestamps
from generate_pointcloud_npz import *
#from generate_pointcloud_npz import carla_camera_intrinsics
#from generate_pointcloud_npz import load_T_cv_opencv
# scene name hier setzen
scene_name = "/media/raid/leonie/001__10_sg_sorted"
BASE_ROOT = Path("/media/raid/leonie/001_10/cam")  # current directory contains F_front, FL_front_left, ...
SKY_ROOT = Path("/media/raid/leonie/001_10/sky")  # contains recordings_sky/F_front, etc.
LIDAR_ROOT = Path("/media/raid/leonie/001_10/lidar")
EGO_ROOT = Path("/media/raid/leonie/001_10/ego_pose")
### Match frames and rename
rename_sensor_data(scene_name, BASE_ROOT, SKY_ROOT, LIDAR_ROOT, EGO_ROOT)
### Copy Extrinsic and Intrinsic Files to new folder
src_dir = Path("/media/raid/leonie/001_10/extrinsics")
extrinsics_dest_dir = Path(scene_name + "/extrinsics")

extrinsics_dest_dir.mkdir(parents=True, exist_ok=True)

for file in src_dir.iterdir():
    if file.is_file():
        shutil.copy2(file, extrinsics_dest_dir / file.name)

### Process Ego pose
EGO_POSE_DIR = Path("/media/raid/leonie/001__10_sg_sorted/ego_pose/")          # filtered + renamed ego poses

OUT_POSE_DIR = Path(scene_name + "/ego_pose")  
Extrinsics_dir = Path(scene_name + "/extrinsics")
preprocess_ego_pose(EGO_POSE_DIR, Extrinsics_dir, OUT_POSE_DIR)
### Generate timestamps 
timestamps_path = Path(scene_name) / "timestamps.json"
generate_timestamps(OUT_POSE_DIR, timestamps_path)

### Generate Pointcloud
# LiDAR extrinsics: T_vs_lidar (lidar -> vehicle)
LIDAR_ROOT = Path(scene_name + "/lidar")    # after renaming script
OUTPUT_PATH = Path(scene_name + "/pointcloud_clear.npz") 
K_1 = carla_camera_intrinsics(width=960, height=640, fov_deg=50.07)
K_2 = carla_camera_intrinsics(width=960, height=520, fov_deg=50.07)
cameras = {
    "FRONT": {
        "K": K_1,
        "T_cv": load_T_cv_opencv(Path(extrinsics_dest_dir)/ "0.txt"),
        "W": 960,
        "H": 640,
    },
    "FRONT_LEFT": {
        "K": K_1,
        "T_cv": load_T_cv_opencv(Path(extrinsics_dest_dir) / "1.txt"),
        "W": 960,
        "H": 640,
    },
    "FRONT_RIGHT": {
        "K": K_1,
        "T_cv": load_T_cv_opencv(Path(extrinsics_dest_dir) / "2.txt"),
        "W": 960,
        "H": 640,
    },
    "SIDE_LEFT": {
        "K": K_2,
        "T_cv": load_T_cv_opencv(Path(extrinsics_dest_dir) / "3.txt"),
        "W": 960,
        "H": 520,
    },
    "SIDE_RIGHT": {
        "K": K_2,
        "T_cv": load_T_cv_opencv(Path(extrinsics_dest_dir) / "4.txt"),
        "W": 960,
        "H": 520,
    },
}
T_vs_lidar = {
    "TOP": load_extrinsic_from_file(Path("/media/raid/leonie/001_10/extrinsics_lidar/TOP.txt")),
    "FRONT": load_extrinsic_from_file(Path("/media/raid/leonie/001_10/extrinsics_lidar/FRONT.txt")),
    "REAR": load_extrinsic_from_file(Path("/media/raid/leonie/001_10/extrinsics_lidar/REAR.txt")),
    "SIDE_LEFT": load_extrinsic_from_file(Path("/media/raid/leonie/001_10/extrinsics_lidar/SIDE_LEFT.txt")),
    "SIDE_RIGHT": load_extrinsic_from_file(Path("/media/raid/leonie/001_10/extrinsics_lidar/SIDE_RIGHT.txt")),
}
run_dataparser(
        T_vs_lidar,
        cameras,
        lidar_root=LIDAR_ROOT,
        save_path=OUTPUT_PATH,
        
    )