### In this file the cameras and lidar are mounted to the positions on the ego vehicle in the same positions as waymo open dataset
import carla, os, time, math
import numpy as np
import json
from PIL import Image
from pathlib import Path
import cv2
from carla import Transform, Location
from pose_buffer import get_pose
import sys

# =================== Config ===================
### Todo auslagerung in main function und andere functions
HOST, PORT = "localhost", 2000
MAP_NAME = "Town01"
### Set parameters
DURATION_SEC = 45 
FOV_DEG = 50.07 
VEHICLE_ID = "vehicle.dodge.charger_2020"
SPAWN_INDEX = 0
WAYMO_CALIB_JSON = "segment-waymo_lidar_calib.json" 
SKY_ID = 11  # CARLA semantic class for Sky

cams = []
sky_cams = []
saved_lidar_files = 0
### debug function
def on_lidar(meas, sensor, vehicle):
    pts = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1, 4)[:, :3]

    T_sw = np.array(sensor.get_transform().get_matrix())           # sensor->world
    T_vw = np.array(vehicle.get_transform().get_inverse_matrix())  # world->vehicle
    T_vs = T_vw @ T_sw                                             # sensor->vehicle

    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
    pts_v = (T_vs @ pts_h.T).T[:, :3]

    print(f"[{sensor.attributes.get('role_name', 'lidar')}] "
          f"y(vehicle) min={pts_v[:,1].min():.2f} "
          f"mean={pts_v[:,1].mean():.2f} "
          f"max={pts_v[:,1].max():.2f}")

def waymo_extrinsic_to_carla_transform(T_vs):
    """
    Convert Waymo T_vehicle<-sensor to CARLA vehicle frame transform
    for sensor attachment.
    """

    T_vs = np.array(T_vs, dtype=np.float64).reshape(4, 4)

    # Waymo vehicle (y-left) → CARLA vehicle (y-right)
    M = np.diag([1.0, -1.0, 1.0, 1.0])

    T_carla = M @ T_vs @ M

    R = T_carla[:3, :3]
    t = T_carla[:3, 3]

    # Extract ZYX Euler (CARLA expects yaw(Z), pitch(Y), roll(X))
    sy = -R[2, 0]
    pitch = math.asin(np.clip(sy, -1.0, 1.0))
    cp = math.cos(pitch)

    if abs(cp) > 1e-6:
        yaw  = math.atan2(R[1, 0], R[0, 0])
        roll = math.atan2(R[2, 1], R[2, 2])
    else:
        yaw  = math.atan2(-R[0, 1], R[1, 1])
        roll = 0.0

    loc = carla.Location(x=float(t[0]), y=float(t[1]), z=float(t[2]))
    rot = carla.Rotation(
        pitch=math.degrees(pitch),
        yaw=math.degrees(yaw),
        roll=math.degrees(roll),
    )

    return carla.Transform(loc, rot)

### helper function for recording ego positions
def carla_to_waymo_basis_4x4(T):
    M = np.diag([1.0, -1.0, 1.0, 1.0])
    return M @ T @ M
    
### mount cameras on the car
def attach_rgb_cam(world, bp_lib, vehicle, name, transform, save_root, res_xy, fov_deg=FOV_DEG, out_dir_ego_pose=None, distortion=None):
 
    print("Cameraname " + str(name))
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(res_xy[0]))
    cam_bp.set_attribute("image_size_y", str(res_xy[1]))
    cam_bp.set_attribute("fov", str(fov_deg))
    cam_bp.set_attribute("sensor_tick", "0.0")  # lock to world ticks
    ## für die distortion: wenn dass zu schlecht ist später mit opencv machen
    #cam_bp.set_attribute("lens_k", "0.032316")         # ~k1
    #cam_bp.set_attribute("lens_kcube", "-0.321412")    # ~k2
    cam_bp.set_attribute("lens_circle_multiplier", "0.0")  # keep vignette off unless desired

    simulation_running = True ### if set to false simulation will be destroyed
    img_saved_counter = 0 ### counts how many images have been saved
    # Optional distortion (CARLA’s simplified model)
    if distortion:
        for k, v in distortion.items():
            cam_bp.set_attribute(k, str(v))

    folder = os.path.join(save_root, name)
    os.makedirs(folder, exist_ok=True)

    cam = world.spawn_actor(cam_bp, transform, attach_to=vehicle)
    #cam.listen(lambda img, folder=folder: img.save_to_disk(f"{folder}/{img.frame:06d}.png"))
    def rgb_callback(img):

        print("camera frame:", img.frame)

        # Bild speichern
        nonlocal img_saved_counter
        img.save_to_disk(f"{folder}/{img.frame:06d}.png")
        img_saved_counter += 1
        if img_saved_counter == 300:
            cleanup_simulation()
        #out_dir_ego_pose = Path("/home/Leonie/Documents/001_10_hard_rain_noon/ego_pose")
        # Ego nur bei einer Primary-Cam speichern
       
        T_wv = get_pose(img.frame)
        if out_dir_ego_pose:
            if T_wv is None:
                print(f"Pose for frame {img.frame} not ready yet")
                return

            save_ego_pose_per_frame(
                Path(out_dir_ego_pose),
                img.frame,
                T_wv
            )

        # Camera pose
        T_wc = np.array(cam.get_transform().get_matrix(), dtype=np.float64)

        # CARLA → Waymo flip
        M = np.diag([1, -1, 1, 1])

        T_vc_carla = np.linalg.inv(T_wv) @ T_wc
        #T_vc_waymo = M @ T_vc_carla @ M


    cam.listen(rgb_callback)

    return cam

def cleanup_simulation():
    print("---------------------")
    print("cleaning up")
    global cams
    global sky_cams
    for cam in cams:
        if cam is not None:
            cam.stop()
            cam.destroy()
            print("destroyed")
    #print("sky_cams:" + str(sky_cams))
    # TODO: sky_cams sauber destroyen
    for sky_cam in sky_cams:
        if sky_cam is not None:
            sky_cam.stop()
            sky_cam.destroy()
            print("destroyed")

    #print("sky_cams:" + str(sky_cams))
    client = carla.Client(HOST, PORT)
    client.reload_world()
    raise SystemExit(0)

def waymo_extrinsic_to_carla_transform_lidar(T_vs):
    """
    Convert a Waymo extrinsic (4x4, T_vehicle<-sensor) to a CARLA Transform.
    Waymo vehicle frame: x fwd, y LEFT, z up (RH)
    CARLA/Unreal vehicle frame: x fwd, y RIGHT, z up
    Use M = diag(1,-1,1) for change of basis.
    """
    T = np.array(T_vs, dtype=np.float64).reshape(4, 4)
    R_w = T[:3, :3]
    t_w = T[:3, 3]

    M = np.diag([1.0, -1.0, 1.0])  # flip Y
    R_c = M @ R_w @ M
    t_c = M @ t_w

    # Z-Y-X (yaw-pitch-roll) extraction consistent with CARLA's Rotation
    sy = -R_c[2, 0]  # -sin(pitch)
    pitch = math.asin(max(-1.0, min(1.0, sy)))
    cp = math.cos(pitch)

    if abs(cp) > 1e-6:
        yaw = math.atan2(R_c[1, 0], R_c[0, 0])
        roll = math.atan2(R_c[2, 1], R_c[2, 2])
    else:
        # Gimbal lock fallback
        yaw = math.atan2(-R_c[0, 1], R_c[1, 1])
        roll = 0.0

    yaw_deg = math.degrees(yaw)
    pitch_deg = math.degrees(pitch)
    roll_deg = math.degrees(roll)

    loc = carla.Location(
        x=float(t_c[0]),
        y=float(t_c[1]),
        z=float(t_c[2])
    )
    rot = carla.Rotation(
        pitch=float(pitch_deg),
        yaw=float(yaw_deg),
        roll=float(roll_deg)
    )
    return carla.Transform(loc, rot)

def attach_lidar(
    world,
    bp_lib,
    vehicle,
    name,
    transform,
    range_m,
    upper_fov_deg,
    lower_fov_deg,
    horiz_fov_deg,
    channels,
    save_root,
    rotation_frequency=10.0,
    points_per_second=1_000_000
):
    """
    Spawn a LiDAR attached to 'vehicle' with a given CARLA Transform.
    LiDAR is configured to approx. match Waymo specs:

    - range_m          : max range in meters (75m TOP, 20m short range)
    - upper_fov_deg    : upper vertical FOV limit
    - lower_fov_deg    : lower vertical FOV limit
    - horiz_fov_deg    : horizontal FOV (360 for TOP, z.B. 90 for others)
    - channels         : number of vertical channels (e.g. 64 for TOP)
    - rotation_frequency: Hz, 10 Hz wie im Waymo Datensatz
    - points_per_second: sampling density
    """
    lid_bp = bp_lib.find("sensor.lidar.ray_cast")

    lid_bp.set_attribute("range", str(range_m))
    lid_bp.set_attribute("upper_fov", str(upper_fov_deg))
    lid_bp.set_attribute("lower_fov", str(lower_fov_deg))
    lid_bp.set_attribute("horizontal_fov", str(horiz_fov_deg))
    lid_bp.set_attribute("channels", str(channels))
    lid_bp.set_attribute("rotation_frequency", str(rotation_frequency))
    lid_bp.set_attribute("points_per_second", str(points_per_second))

    # in Sync-Mode: 0.0 => ein Scan pro world.tick()
    lid_bp.set_attribute("sensor_tick", "0.0")

    folder = os.path.join(save_root, name)
    os.makedirs(folder, exist_ok=True)

    lidar = world.spawn_actor(lid_bp, transform, attach_to=vehicle)

    # einfache Speicherung als .ply
    
    lidar.listen(
        lambda meas, folder=folder: (meas.save_to_disk(
            f"{folder}/{meas.frame:06d}.ply"),
            lidar_raw_callback(meas, folder)
        )
    )
    #lidar.listen(lambda meas, s=lidar, v=vehicle: on_lidar(meas, s, v))

    #print("TOP lidar transform:", lidar.get_transform())
    #print("rotation_frequency:", lidar.attributes.get("rotation_frequency"))
    return lidar

def attach_sky_mask_cam(world, bp_lib, vehicle, name, transform, save_root,
                        res_xy, fov_deg=FOV_DEG,
                        sky_id=SKY_ID):
    seg_bp = bp_lib.find("sensor.camera.semantic_segmentation")
    seg_bp.set_attribute("image_size_x", str(res_xy[0]))
    seg_bp.set_attribute("image_size_y", str(res_xy[1]))
    seg_bp.set_attribute("fov", str(fov_deg))
    seg_bp.set_attribute("sensor_tick", "0.0")
    seg_bp.set_attribute("role_name", f"sky_{name}")

    folder = os.path.join(save_root, name)
    os.makedirs(folder, exist_ok=True)

    seg = world.spawn_actor(seg_bp, transform, attach_to=vehicle)

    def seg_callback(image, folder=folder, sky_id=sky_id):
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        class_ids = arr[:, :, 2]  # CARLA semantic class channel
        sky_mask = (class_ids == sky_id).astype(np.uint8) * 255
        Image.fromarray(sky_mask).save(f"{folder}/{image.frame:06d}.png")

    seg.listen(seg_callback)
    return seg

def waymo_Tvs_to_carla_transform_attached(T_vs):
    """
    Convert Waymo T_vehicle<-sensor to CARLA vehicle frame
    for sensor attachment.
    """

    T_vs = np.array(T_vs, dtype=np.float64).reshape(4, 4)

    # Waymo vehicle (y-left) → CARLA vehicle (y-right)
    M = np.diag([1.0, -1.0, 1.0, 1.0])

    T_carla = M @ T_vs @ M

    R = T_carla[:3, :3]
    t = T_carla[:3, 3]

    # Convert rotation matrix to yaw/pitch/roll
    sy = -R[2, 0]
    pitch = math.asin(np.clip(sy, -1.0, 1.0))
    cp = math.cos(pitch)

    if abs(cp) > 1e-6:
        yaw  = math.atan2(R[1, 0], R[0, 0])
        roll = math.atan2(R[2, 1], R[2, 2])
    else:
        yaw  = math.atan2(-R[0, 1], R[1, 1])
        roll = 0.0

    loc = carla.Location(x=float(t[0]), y=float(t[1]), z=float(t[2]))
    rot = carla.Rotation(
        pitch=math.degrees(pitch),
        yaw=math.degrees(yaw),
        roll=math.degrees(roll),
    )

    return carla.Transform(loc, rot)

def load_waymo_calib(path):
    with open(path, "r") as f:
        return json.load(f)

def get_T_vs(calib, group, name):
    """
    group: 'cameras' or 'lidars'
    name : e.g. 'FRONT_LEFT', 'TOP'
    returns length-16 list (row-major) for T_vehicle<-sensor
    """
    return calib[group][name]["extrinsic_T_vehicle_from_sensor"]["row_major_16"]

def save_intrinsics(camera_name, width, height, fov_deg, out_dir):
    fov_rad = math.radians(fov_deg)

    fx = (width / 2.0) / math.tan(fov_rad / 2.0)
    fy = fx                  # CARLA uses square pixels
    cx = width / 2.0
    cy = height / 2.0
    data = {
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
    }
    out_dir = Path(out_dir)
    path = out_dir / f"{camera_name}.txt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with path.open("w") as f:
        f.write(f"{fx:.18e}\n")
        f.write(f"{fy:.18e}\n")
        f.write(f"{cx:.18e}\n")
        f.write(f"{cy:.18e}\n")

def carla_T_vehicle_from_camera(vehicle, cam, path):
    """
    Save T_vehicle<-camera (4x4)
    """
    print("-------------------------------")
    print("cam: " + str(cam))
    """
    T_wv = np.array(vehicle.get_transform().get_matrix(), dtype=np.float64)
    T_wc = np.array(cam.get_transform().get_matrix(), dtype=np.float64)
    M = np.diag([1, -1, 1, 1])
    
    # vehicle <- camera
    T_vc_carla = np.linalg.inv(T_wv) @ T_wc
    T_vc = M @ T_vc_carla @ M
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with path.open("w") as f:
        for r in range(4):
            f.write(" ".join(f"{T_vc[r, c]:.18e}" for c in range(4)) + "\n")"""

### Save extrinsics for LiDAR
def carla_T_vehicle_from_lidar(vehicle, lidar):
    T_wv = np.array(vehicle.get_transform().get_matrix(), dtype=np.float64)
    T_wl = np.array(lidar.get_transform().get_matrix(), dtype=np.float64)
    return np.linalg.inv(T_wv) @ T_wl


def save_extrinsic(T, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in range(4):
            f.write(" ".join(f"{T[r,c]:.18e}" for c in range(4)) + "\n")

def save_ego_pose_per_frame(base_dir: Path, frame: int, T_wv: np.ndarray):
    base_dir.mkdir(parents=True, exist_ok=True)
    path = base_dir / f"{frame:06d}.txt"
    with path.open("w") as f:
        for r in range(4):
            f.write(" ".join(f"{T_wv[r,c]:.18e}" for c in range(4)) + "\n")

### To save intensities (needed for S3Gaussian)
def lidar_raw_callback(meas, folder):
    global saved_lidar_files
    saved_lidar_files += 1
    if saved_lidar_files == 1900:
        cleanup_simulation()
    pts = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1, 4)
    pts.astype(np.float32).tofile(f"{folder}/{meas.frame:06d}.bin")


def mount_sensors(cfg, world, vehicle):
    print("mounting sensors")
    sensor_lst = cfg["sensors"]
    bp_lib = world.get_blueprint_library()
    ### Spawn 5 cameras and attach to vehicle
    ### Load calibration from json
    calib = load_waymo_calib(WAYMO_CALIB_JSON) 

    global cams
    global sky_cams
    ### Load data from config
    OUT_DIR_CAM = cfg["save_dirs"]["OUT_DIR_CAM"]
    OUT_DIR_SKY = cfg["save_dirs"]["OUT_DIR_SKY"]
    OUT_DIR_Intrinsics = cfg["save_dirs"]["OUT_DIR_Intrinsics"]
    OUT_DIR_Extrinsics = cfg["save_dirs"]["OUT_DIR_Extrinsics"]
    OUT_DIR_EXTRINSICS_LIDAR = cfg["save_dirs"]["OUT_DIR_EXTRINSICS_LIDAR"]
    OUT_DIR_EGO_POSE = cfg["save_dirs"]["OUT_DIR_EGO_POSE"]
    front_res = cfg["cam_resolution"]["front_cams"]
    print("front_res" + str(front_res))
    RES_X, RES_Y = front_res
    side_res  = cfg["cam_resolution"]["side_cams"]
    RES_X_side, RES_Y_side = side_res

    if "F_front_cam" in sensor_lst:
        T_front_vs = get_T_vs(calib, "cameras", "FRONT")
        tf_front = waymo_Tvs_to_carla_transform_attached(T_front_vs)

        cams.append(
            attach_rgb_cam(
                world, bp_lib, vehicle, name="F_front",
                transform=tf_front,
                save_root=OUT_DIR_CAM,
                res_xy=(RES_X, RES_Y),  # runtime res (you can set 1920x1280 for final)
                fov_deg=FOV_DEG,
                out_dir_ego_pose=OUT_DIR_EGO_POSE
                # Optional: approximate OpenCV radial distortion (k1,k2) -> (lens_k,lens_kcube)
                # distortion={"lens_k": 0.032316, "lens_kcube": -0.321412}
            )
        )
        save_intrinsics("F_front", RES_X, RES_Y, FOV_DEG, OUT_DIR_Intrinsics)
        ### Saving camera extrinsics
        file_name = Path(OUT_DIR_Extrinsics + "/0.txt")
        cam_tmp = cams[-1]
        carla_T_vehicle_from_camera(vehicle, cam_tmp, file_name)
        sky_cams.append(attach_sky_mask_cam(world, bp_lib, vehicle, name="F_front", transform=tf_front, save_root=OUT_DIR_SKY,
                                    res_xy=(RES_X, RES_Y), fov_deg=FOV_DEG))
  
    if "FL_front_left_cam" in sensor_lst:
        T_fl_vs = get_T_vs(calib, "cameras", "FRONT_LEFT")
        tf_fl = waymo_Tvs_to_carla_transform_attached(T_fl_vs)

        cams.append(
            attach_rgb_cam(
                world, bp_lib, vehicle, name="FL_front_left",
                transform=tf_fl,
                save_root=OUT_DIR_CAM,
                res_xy=(RES_X, RES_Y),   # for performance; final: 1920x1280
                fov_deg=FOV_DEG,
                # distortion={"lens_k": 0.032316, "lens_kcube": -0.321412}
            )
        )
        save_intrinsics("FL", RES_X, RES_Y, FOV_DEG, OUT_DIR_Intrinsics)
        ### Saving camera extrinsics
        file_name = Path(OUT_DIR_Extrinsics + "/1.txt")
        cam_tmp = cams[-1]
        carla_T_vehicle_from_camera(vehicle, cam_tmp, file_name)

        sky_cams.append(attach_sky_mask_cam(world, bp_lib, vehicle, name="FL_front_left", transform=tf_fl, save_root=OUT_DIR_SKY,
                                    res_xy=(RES_X, RES_Y), fov_deg=FOV_DEG))

    
    if "FR_front_right_cam" in sensor_lst:
        # # FRONT-RIGHT (Waymo -45° -> CARLA +45°)
        T_fr_vs = get_T_vs(calib, "cameras", "FRONT_RIGHT")
        tf_fr = waymo_Tvs_to_carla_transform_attached(T_fr_vs)
        
        cams.append(attach_rgb_cam(world, bp_lib, vehicle, "FR_front_right", tf_fr, save_root=OUT_DIR_CAM,
                                    res_xy=(RES_X, RES_Y), fov_deg=FOV_DEG))
        save_intrinsics("FR", RES_X, RES_Y, FOV_DEG, OUT_DIR_Intrinsics)
        ### Saving camera extrinsics
        file_name = Path(OUT_DIR_Extrinsics + "/2.txt")
        print("cams" + str(cams))
        cam_tmp = cams[-1]
        carla_T_vehicle_from_camera(vehicle, cam_tmp, file_name)
    
        sky_cams.append(attach_sky_mask_cam(world, bp_lib, vehicle, name="FR_front_right", transform=tf_fr, save_root=OUT_DIR_SKY,
                                    res_xy=(RES_X, RES_Y), fov_deg=FOV_DEG))
        

    if "SL_side_left_cam" in sensor_lst:
        # # SIDE-LEFT (Waymo +90° -> CARLA -90°). Native SL resolution is 1920x1040.
        T_sl_vs = get_T_vs(calib, "cameras", "SIDE_LEFT")
        tf_sl = waymo_Tvs_to_carla_transform_attached(T_sl_vs)

        cams.append(attach_rgb_cam(world, bp_lib, vehicle, "SL_side_left", tf_sl, save_root=OUT_DIR_CAM, 
                                    res_xy=(RES_X_side, RES_Y_side),  # scaled 1920x1040
                                    fov_deg=FOV_DEG))
        save_intrinsics("SL", 960, 520, FOV_DEG, OUT_DIR_Intrinsics)
        
        ### Saving camera extrinsics
        file_name = Path(OUT_DIR_Extrinsics + "/3.txt")
        cam_tmp = cams[-1]
        carla_T_vehicle_from_camera(vehicle, cam_tmp, file_name)

        sky_cams.append(attach_sky_mask_cam(world, bp_lib, vehicle, name="SL_side_left", transform=tf_sl, save_root=OUT_DIR_SKY,
                                    res_xy=(RES_X_side, RES_Y_side), fov_deg=FOV_DEG))
        
    
    if "SR_side_right_cam" in sensor_lst:
        # SIDE-RIGHT (Waymo -90° -> CARLA +90°). Native SR resolution is 1920x1040.
        T_sr_vs = get_T_vs(calib, "cameras", "SIDE_RIGHT")
        tf_sr = waymo_Tvs_to_carla_transform_attached(T_sr_vs)
        cams.append(attach_rgb_cam(world, bp_lib, vehicle, "SR_side_right", tf_sr, save_root=OUT_DIR_CAM, 
                                    res_xy=(RES_X_side, RES_Y_side),
                                    fov_deg=FOV_DEG))
        save_intrinsics("SR", 960, 520, FOV_DEG, OUT_DIR_Intrinsics)
        ### Saving camera extrinsics
        file_name = Path(OUT_DIR_Extrinsics + "/4.txt")
        cam_tmp = cams[-1]
        carla_T_vehicle_from_camera(vehicle, cam_tmp, file_name)

        sky_cams.append(attach_sky_mask_cam(world, bp_lib, vehicle, name="SR_side_right", transform=tf_sr, save_root=OUT_DIR_SKY,
                                    res_xy=(RES_X_side, RES_Y_side), fov_deg=FOV_DEG))
       
    ### Spawn LiDARs and attach to vehicle
    lidars = []
    OUT_DIR_LIDAR = cfg["save_dirs"]["OUT_DIR_LIDAR"]
    if "Top_lidar" in sensor_lst:
        # 1) TOP LiDAR (360° FOV, lange Reichweite, Waymo TOP)
        #    VFOV ~ [-17.6°, +2.4°], Range 75 m, 64 Kanäle
        
        T_top_vs_lidar = get_T_vs(calib, "lidars", "TOP")
        tf_top_lidar = waymo_Tvs_to_carla_transform_attached(T_top_vs_lidar)

        lidars.append(
            attach_lidar(
                world, bp_lib, vehicle, name="TOP",
                transform=tf_top_lidar,
                range_m=75.0,
                upper_fov_deg=2.4,
                lower_fov_deg=-17.6,
                horiz_fov_deg=360.0,
                channels=64,
                save_root=OUT_DIR_LIDAR,
                rotation_frequency=10.0,
                points_per_second=1_000_000,

            )
        )
        lidar_tmp = lidars[-1]
        save_extrinsic(
        carla_T_vehicle_from_lidar(vehicle, lidar_tmp),
        Path(OUT_DIR_EXTRINSICS_LIDAR + "/TOP.txt")
        )
    
    if "Front_lidar" in sensor_lst:
        # 2) FRONT LiDAR (kurze Reichweite, nach vorne, Waymo FRONT)
        #    VFOV ~ [-90°, +30°], Range 20 m
        tf_front_lidar = waymo_Tvs_to_carla_transform_attached(get_T_vs(calib, "lidars", "FRONT"))
        lidars.append(
            attach_lidar(
                world, bp_lib, vehicle, name="FRONT",
                transform=tf_front_lidar,
                range_m=20.0,
                upper_fov_deg=30.0,
                lower_fov_deg=-90.0,
                horiz_fov_deg=90.0,   # z.B. 90° nach vorne
                channels=32,
                save_root=OUT_DIR_LIDAR,
                rotation_frequency=10.0,
                points_per_second=400_000,
            )
        )
        lidar_tmp = lidars[-1]
        save_extrinsic(
        carla_T_vehicle_from_lidar(vehicle, lidar_tmp),
        Path(OUT_DIR_EXTRINSICS_LIDAR + "/FRONT.txt")
        )

    if "Rear_lidar" in sensor_lst:
        tf_rear_lidar  = waymo_Tvs_to_carla_transform_attached(get_T_vs(calib, "lidars", "REAR"))
        lidars.append(
            attach_lidar(
                world, bp_lib, vehicle, name="REAR",
                transform=tf_rear_lidar,
                range_m=20.0,
                upper_fov_deg=30.0,
                lower_fov_deg=-90.0,
                horiz_fov_deg=90.0,
                channels=32,
                save_root=OUT_DIR_LIDAR,
                rotation_frequency=10.0,
                points_per_second=400_000,
            )
        )
        lidar_tmp = lidars[-1]
        save_extrinsic(
        carla_T_vehicle_from_lidar(vehicle, lidar_tmp),
        Path(OUT_DIR_EXTRINSICS_LIDAR + "/REAR.txt")
        )

    if "Side_left_lidar" in sensor_lst:
        tf_sl_lidar    = waymo_Tvs_to_carla_transform_attached(get_T_vs(calib, "lidars", "SIDE_LEFT"))
        lidars.append(
            attach_lidar(
                world, bp_lib, vehicle, name="SIDE_LEFT",
                transform=tf_sl_lidar,
                range_m=20.0,
                upper_fov_deg=30.0,
                lower_fov_deg=-90.0,
                horiz_fov_deg=90.0,
                channels=32,
                save_root=OUT_DIR_LIDAR,
                rotation_frequency=10.0,
                points_per_second=400_000,
            )
        )
        lidar_tmp = lidars[-1]
        save_extrinsic(
        carla_T_vehicle_from_lidar(vehicle, lidar_tmp),
        Path(OUT_DIR_EXTRINSICS_LIDAR + "/SIDE_LEFT.txt")
        )

    if "Side_right_lidar" in sensor_lst:
        tf_sr_lidar    = waymo_Tvs_to_carla_transform_attached(get_T_vs(calib, "lidars", "SIDE_RIGHT"))
        lidars.append(
            attach_lidar(
                world, bp_lib, vehicle, name="SIDE_RIGHT",
                transform=tf_sr_lidar,
                range_m=20.0,
                upper_fov_deg=30.0,
                lower_fov_deg=-90.0,
                horiz_fov_deg=90.0,
                channels=32,
                save_root=OUT_DIR_LIDAR,
                rotation_frequency=10.0,
                points_per_second=400_000,
            )
        )
        lidar_tmp = lidars[-1]
        save_extrinsic(
        carla_T_vehicle_from_lidar(vehicle, lidar_tmp),
        Path(OUT_DIR_EXTRINSICS_LIDAR + "/SIDE_RIGHT.txt")
        )
    
    print("Recording LiDARs to:", OUT_DIR_LIDAR)
    #print("Aktive LiDAR Sensoren:", [l.id for l in lidars])
    return cams, sky_cams, lidars

def construct_ego_vehicle(traffic_manager, world, cfg, route_1, ego_spawn_point):
    
    print("inside ego cameras function")
    
    # TODO: den auskommentierten folgenden Teil löschen, falls es ohne funktioniert
    client = carla.Client(HOST, PORT)
    client.set_timeout(120.0)

    start = world.get_snapshot().timestamp.elapsed_seconds # für den recorder

    ### spawn the ego vehicle
    bp_lib = world.get_blueprint_library()
    veh_bp = bp_lib.find(VEHICLE_ID)
    veh_bp.set_attribute("role_name", "ego")
    spawn_points = world.get_map().get_spawn_points()
    spawn_point =  ego_spawn_point #spawn_points[104]#[79]
    vehicle = world.try_spawn_actor(veh_bp, spawn_point)
    print("ego spawn point" + str(ego_spawn_point))
    if not vehicle:
        raise RuntimeError("Vehicle spawn failed")
    print(f"Spawned: {vehicle.type_id} at {spawn_point.location}")

    ### Turn on night lights
    # TODO: bei Tag ausschalten?
    lights = (carla.VehicleLightState.Position |
              carla.VehicleLightState.LowBeam)
    vehicle.set_light_state(carla.VehicleLightState(lights))

    ### Mounting sensors
    cams, sky_cams, lidars = mount_sensors(cfg, world, vehicle)

    ### Move egoe vehicle
    ### Get the car moving
    vehicle.set_autopilot(True)
    traffic_manager.update_vehicle_lights(vehicle, True)
    traffic_manager.random_left_lanechange_percentage(vehicle, 0)
    traffic_manager.random_right_lanechange_percentage(vehicle, 0)
    traffic_manager.auto_lane_change(vehicle, False)

    traffic_manager.set_path(vehicle, route_1)
    # TODO: Implement Sensor cleanup
    #finally:
        # cleanup
    #     for c in cams:
    #         c.stop()
    #         if c.is_alive: c.destroy()
    return vehicle, cams, sky_cams, lidars



