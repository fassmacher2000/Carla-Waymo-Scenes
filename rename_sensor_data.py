### Nimmt aus den aufgenommen Daten die passende Anzahl raus und matcht
### dann werden die files wie in waymo passend umbenannt
### Es wird frame 50 bis 250 verwendet, damit die Simulation auf jeden Fall schon
### voll in Gang ist und "keine Autos vom Himmel fallen"
from pathlib import Path
from collections import defaultdict
import shutil

# --- Configuration ---
SUBFOLDERS = [
    ("F_front", 0),
    ("FL_front_left", 1),
    ("FR_front_right", 2),
    ("SL_side_left", 3),
    ("SR_side_right", 4),
]
# --- LiDAR configuration ---

LIDAR_SUBFOLDERS = [
    "TOP",
    "FRONT",
    "REAR",
    "SIDE_LEFT",
    "SIDE_RIGHT",
]

LIDAR_EXT = ".ply"
LIDAR_EXT_INTENSITY = ".bin"


SOURCE_START_INDEX = 50
SOURCE_END_INDEX = 248   # inklusiv; ergibt genau 200 Frames
NUM_SAMPLES = SOURCE_END_INDEX - SOURCE_START_INDEX + 1  # 200
TARGET_LAST_INDEX = NUM_SAMPLES - 1  # 199

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# If multiple files share the same stem within a folder, choose which to copy
PICK_STRATEGY = "lexicographic"  # "lexicographic" or "first_seen"


def list_sorted_files(folder: Path, allowed_exts=None):
    """
    Return sorted list of files in folder (non-recursive).
    If allowed_exts is provided, filter by suffix.
    """
    files = [
        p for p in folder.iterdir()
        if p.is_file() and (allowed_exts is None or p.suffix.lower() in allowed_exts)
    ]
    return sorted(files, key=lambda x: x.name)


def rename_sensor_data(scene_name, BASE_ROOT, SKY_ROOT, LIDAR_ROOT, EGO_ROOT):
    DEST_BASE = Path(scene_name) / "images"
    DEST_SKY = Path(scene_name) / "sky_mask"
    DEST_EGO = Path(scene_name) / "ego_pose"
    DEST_LIDAR = Path(scene_name) / "lidar"

    DEST_BASE.mkdir(parents=True, exist_ok=True)
    DEST_SKY.mkdir(parents=True, exist_ok=True)
    DEST_EGO.mkdir(parents=True, exist_ok=True)
    DEST_LIDAR.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Cameras + Sky
    # -------------------------
    base_file_lists = []
    sky_file_lists = []

    for name, idx in SUBFOLDERS:
        base_folder = BASE_ROOT / name
        sky_folder = SKY_ROOT / name

        if not base_folder.is_dir():
            raise FileNotFoundError(base_folder)
        if not sky_folder.is_dir():
            raise FileNotFoundError(sky_folder)

        base_files = list_sorted_files(base_folder, IMAGE_EXTS)
        sky_files = list_sorted_files(sky_folder, IMAGE_EXTS)

        if len(base_files) < SOURCE_END_INDEX:
            raise RuntimeError(f"Not enough images in {base_folder}")
        if len(sky_files) < SOURCE_END_INDEX:
            raise RuntimeError(f"Not enough sky masks in {sky_folder}")

        base_file_lists.append((idx, base_files))
        sky_file_lists.append((idx, sky_files))

    # -------------------------
    # Ego poses
    # -------------------------
    ego_files = list_sorted_files(EGO_ROOT, {".txt"})
    if len(ego_files) < SOURCE_END_INDEX:
        raise RuntimeError("Not enough ego pose files")

    # -------------------------
    # LiDAR
    # -------------------------
    lidar_file_lists = {}
    lidar_intensity_lists = {}
    for name in LIDAR_SUBFOLDERS:
        folder = LIDAR_ROOT / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)

        ply_files = list_sorted_files(folder, {LIDAR_EXT})
        bin_files = list_sorted_files(folder, {LIDAR_EXT_INTENSITY})
        if len(ply_files) < NUM_SAMPLES:
            raise RuntimeError(f"Not enough LiDAR PLY files in {folder}")

        if len(bin_files) < NUM_SAMPLES:
            raise RuntimeError(f"Not enough LiDAR BIN files in {folder}")

        # Optional safety check: make sure stems match
        for p, b in zip(ply_files, bin_files):
            if p.stem != b.stem:
                raise RuntimeError(f"Frame mismatch: {p} vs {b}")

        lidar_file_lists[name] = ply_files
        lidar_intensity_lists[name] = bin_files

    # Kopierschleife
    for target_i, source_i in enumerate(range(SOURCE_START_INDEX, SOURCE_END_INDEX + 1)):

        # Cameras
        for idx, file_list in base_file_lists:
            src = file_list[source_i]
            dst = DEST_BASE / f"{target_i:06d}_{idx}{src.suffix.lower()}"
            shutil.copy2(src, dst)

        # Sky masks
        for idx, file_list in sky_file_lists:
            src = file_list[source_i]
            dst = DEST_SKY / f"{target_i:06d}_{idx}{src.suffix.lower()}"
            shutil.copy2(src, dst)

        # Ego pose
        shutil.copy2(
            ego_files[source_i],
            DEST_EGO / f"{target_i:06d}.txt"
        )

        # LiDAR
        for lname, file_list in lidar_file_lists.items():
            out_dir = DEST_LIDAR / lname
            out_dir.mkdir(parents=True, exist_ok=True)

            src = file_list[source_i]
            dst = out_dir / f"{target_i:06d}{LIDAR_EXT}"
            shutil.copy2(src, dst)

            src_bin = lidar_intensity_lists[lname][source_i]
            dst_bin = out_dir / f"{target_i:06d}{LIDAR_EXT_INTENSITY}"
            shutil.copy2(src_bin, dst_bin)

    print("Files are renamed")


