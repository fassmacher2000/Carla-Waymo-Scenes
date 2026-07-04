import numpy as np
from threading import Lock

pose_buffer = {}
pose_lock = Lock()

def store_pose(frame: int, T_wv: np.ndarray):
    with pose_lock:
        pose_buffer[frame] = T_wv

def get_pose(frame: int):
    with pose_lock:
        return pose_buffer.get(frame, None)

def has_pose(frame: int):
    with pose_lock:
        return frame in pose_buffer
