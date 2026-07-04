### dieses Scirpt generiert timestamps und speichert die in einer json
### wird für street gaussian gebraucht
### die Startzeit ist einfach irgendwas, da street gaussian nur die relativen Zeitunterschiede
### zur Startzeit berechnet (hoffentlich)
import json
from pathlib import Path

FPS = 10.0
START_TIME = 1510593600.0

WAYMO_CAMERAS = [
    "FRONT",
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "SIDE_LEFT",
    "SIDE_RIGHT",
]

def generate_timestamps(EGO_POSE_DIR, OUT_PATH):
    frames = sorted(
        {p.stem.split("_")[0] for p in EGO_POSE_DIR.glob("*.txt")}
    )

    frame_ts = {}
    for i, frame in enumerate(frames):
        frame_ts[frame] = START_TIME + i / FPS

    timestamps = {"FRAME": frame_ts}

    for cam in WAYMO_CAMERAS:
        timestamps[cam] = frame_ts.copy()

    with OUT_PATH.open("w") as f:
        json.dump(timestamps, f, indent=2)

    print(f"Wrote timestamps.json with {len(frames)} frames")

if __name__ == "__main__":
    generate_timestamps()

