### die ego pose wird pro frame aufgenommen
### die Kamerapose wird nur einmal zum start gespeichert (extrinsics)
### waymo like dient dieses script dann dazu die posen miteainander zu multiplizieren,
### damit für jeden frame für jede kamera dann eine Pose gespeichert werden kann
### Die egopose wird im set traffic gespeichert
from pathlib import Path
import numpy as np

CAMERAS = [
    ("0", 0),
    ("1", 1),
    ("2", 2),
    ("3", 3),
    ("4", 4),
]

# -------- Helpers --------
def load_matrix_txt(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64)

def write_matrix_txt(path: Path, T: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in range(4):
            f.write(" ".join(f"{T[r,c]:.18e}" for c in range(4)) + "\n")

# -------- Main preprocessing --------
def preprocess_ego_pose(EGO_POSE_DIR, CALIB_DIR, OUT_POSE_DIR):
    # load camera extrinsics once
    T_vc = {
        cam: load_matrix_txt(CALIB_DIR / f"{cam}.txt")
        for cam, _ in CAMERAS
    }

    ego_files = sorted(EGO_POSE_DIR.glob("*.txt"))

    if not ego_files:
        raise RuntimeError("No ego pose files found")

    OUT_POSE_DIR.mkdir(parents=True, exist_ok=True)

    for ego_path in ego_files:
        frame = ego_path.stem  # already renamed: 000000, 000001, ...
        T_wv = load_matrix_txt(ego_path)

        for cam, cam_idx in CAMERAS:
            T_wc = T_wv @ T_vc[cam]

            out_path = OUT_POSE_DIR / f"{frame}_{cam_idx}.txt"
            write_matrix_txt(out_path, T_wc)

    print(f"Done. Wrote poses to {OUT_POSE_DIR.resolve()}")
# -------- Run --------
if __name__ == "__main__":
    preprocess_ego_pose("/media/raid/leonie/001_10/ego_pose", "/media/raid/leonie/001_10/extrinsics_cam", "/media/raid/leonie/tst_ego_poses")
