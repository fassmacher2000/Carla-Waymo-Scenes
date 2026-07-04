### Brings raw recorded data into shape to run EmerNeRF
### Prequesites: All data has been generated: 5 cams, 5 skycams, 5 lidar, ego_poses
### To gain more realistic skymasks generate skymasks with street-gaussian afterwards and run combine_skymasks.py
from pathlib import Path
from collections import defaultdict
import shutil
from PIL import Image
import numpy as np
from rename_sensor_data import rename_sensor_data
from generate_lidar_bin_emernerf import generate_emernerf_lidar_bin
import json
import argparse

print("Processing data ... ")
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        required=True,
        help="Path raw data"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Path where processed data should be stored"
    )
    parser.add_argument(
        "--scene_name",
        required=True,
        help="Name of the scene"
    )

    return parser.parse_args()

args = parse_args()
INPUT_ROOT = Path(args.input_dir)
out_dir = Path(args.output_dir)
scene_name = Path(args.scene_name)
OUTPUT_ROOT = Path(out_dir / scene_name)
BASE_ROOT = Path(INPUT_ROOT / "cam")
SKY_ROOT = Path(INPUT_ROOT / "sky")
LIDAR_ROOT = Path(INPUT_ROOT / "lidar")
EGO_ROOT = Path(INPUT_ROOT / "ego_pose")

rename_sensor_data(OUTPUT_ROOT, BASE_ROOT, SKY_ROOT, LIDAR_ROOT, EGO_ROOT)

folder = Path(OUTPUT_ROOT / "images")

for file in folder.glob("*.png"):

    stem = file.stem          
    parts = stem.split("_")

    if len(parts) != 2:
        continue  

    number_str, suffix = parts

    if not number_str.isdigit():
        continue

    number = int(number_str)
    new_stem = f"{number:03d}_{suffix}"
    new_name = new_stem + ".jpg"
    new_path = file.with_name(new_name)

    # Convert and save as JPG
    img = Image.open(file)
    img.convert("RGB").save(new_path, quality=95)

    # dekete png
    file.unlink()

folder = Path(OUTPUT_ROOT / "sky_mask")

for file in folder.glob("*.png"):

    stem = file.stem          
    parts = stem.split("_")

    if len(parts) != 2:
        continue  

    number_str, suffix = parts

    if not number_str.isdigit():
        continue

    number = int(number_str)
    new_stem = f"{number:03d}_{suffix}"
    new_name = new_stem + ".png"
    new_path = file.with_name(new_name)

    # Convert and save as JPG
    img = Image.open(file)
    img.convert("RGB").save(new_path, quality=95)

    # dekete png
    file.unlink()

new = Path(OUTPUT_ROOT / "sky_masks")

folder.rename(new)

folder = Path(OUTPUT_ROOT / "ego_pose")
for file in folder.glob("*.txt"):

    stem = file.stem

    if not stem.isdigit():
        continue

    number = int(stem)
    new_name = f"{number:03d}.txt"
    new_path = file.with_name(new_name)

    if file.name != new_name:
        file.rename(new_path)

folder = Path(OUTPUT_ROOT / "extrinsics")
src_dir = Path("carla_extrinsics")
folder.mkdir(parents=True, exist_ok=True)
for file in src_dir.iterdir():
    if file.is_file():
        shutil.copy2(file, folder / file.name)

folder = Path(OUTPUT_ROOT / "intrinsics")
src_dir = Path("carla_intrinsics")
folder.mkdir(parents=True, exist_ok=True)
for file in src_dir.iterdir():
    if file.is_file():
        shutil.copy2(file, folder / file.name)

lidar_path = Path(OUTPUT_ROOT / "lidar")#hier die schon umbenannten lidar daten
lidar_out_path = Path(OUTPUT_ROOT / "lidar_transformed")
generate_emernerf_lidar_bin(lidar_path, lidar_out_path, "segment-waymo_lidar_calib.json")

folder = Path(OUTPUT_ROOT / "lidar")
shutil.rmtree(folder)

new = Path(OUTPUT_ROOT / "lidar")

lidar_out_path.rename(new)

### Create empty frame json (because it is only checked if it exists and never read)
path_json = Path(OUTPUT_ROOT / "frame_info.json")
with open(path_json, "w") as f: json.dump({}, f, indent=4)

print("Done processing data!")