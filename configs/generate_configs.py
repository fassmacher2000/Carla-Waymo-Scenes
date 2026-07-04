from pathlib import Path
import yaml
import argparse

def main(scene_name, weather, id, mode):
    base_path = Path("configs/base_config.yaml")
    out_dir = Path("configs/" + scene_name)
    out_dir.mkdir(exist_ok=True)

    with base_path.open("r") as f:
        base_cfg = yaml.safe_load(f)

    runs = [
        {"scene": scene_name, "weather": weather,   "run_id": id},
        #{"scene": "scene5", "weather": "HardRainNoon","run_id": "005_12"},
        #{"scene": "scene5", "weather": "WetNoon",     "run_id": "005_13"},
    ]
    cams = ["F_front_cam", "FL_front_left_cam", "FR_front_right_cam", "SL_side_left_cam", "SR_side_right_cam"]
    for cam in cams:
        run = runs[0]
        cfg = dict(base_cfg)
        if cam == "F_front_cam":
            cfg["modus"] = mode
        else:
            cfg["modus"] = "replaying"
        cfg["scene"] = run["scene"]
        cfg["weather"] = run["weather"]
        cfg["sensors"] = cam
        root = f"/home/Leonie/Documents/{scene_name}_{run['run_id']}"
        cfg["save_dirs"] = {
            "OUT_DIR_LIDAR": f"{root}/lidar",
            "OUT_DIR_CAM": f"{root}/cam",
            "OUT_DIR_SKY": f"{root}/sky",
            "OUT_DIR_Intrinsics": f"{root}/intrinsics_cam",
            "OUT_DIR_Extrinsics": f"{root}/extrinsics_cam",
            "OUT_DIR_EGO_POSE": f"{root}/ego_pose",
            "OUT_DIR_EXTRINSICS_LIDAR": f"{root}/extrinsics_lidar",
        }

        out_path = out_dir / f"{scene_name}_{run['run_id']}_{run['weather']}_{cam}.yaml"
        with out_path.open("w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

        print(f"written: {out_path}")

    ### for lidars
    run = runs[0]
    cfg = dict(base_cfg)
    cfg["modus"] = "replaying"
    cfg["scene"] = run["scene"]
    cfg["weather"] = run["weather"]
    cfg["sensors"] = ["Top_lidar", "Front_lidar", "Rear_lidar", "Side_left_lidar", "Side_right_lidar"]
    root = f"/home/Leonie/Documents/{scene_name}_{run['run_id']}"
    cfg["save_dirs"] = {
        "OUT_DIR_LIDAR": f"{root}/lidar",
        "OUT_DIR_CAM": f"{root}/cam",
        "OUT_DIR_SKY": f"{root}/sky",
        "OUT_DIR_Intrinsics": f"{root}/intrinsics_cam",
        "OUT_DIR_Extrinsics": f"{root}/extrinsics_cam",
        "OUT_DIR_EGO_POSE": f"{root}/ego_pose",
        "OUT_DIR_EXTRINSICS_LIDAR": f"{root}/extrinsics_lidar",
    }

    out_path = out_dir / f"{scene_name}_{run['run_id']}_{run['weather']}_lidars.yaml"
    with out_path.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"written: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_name", required=True)
    parser.add_argument("--weather", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--mode", required=True)
    args = parser.parse_args()

    main(args.scene_name, args.weather, args.id, args.mode)