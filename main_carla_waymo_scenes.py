### This file keeps it all together.
import random
import carla
import math
import carla
import random
import time
import numpy as np
import argparse
import yaml
import os
from PIL import Image
from pathlib import Path
from scene1.scene1_traffic import set_traffic_scene1
from scene2.scene2_traffic import set_traffic_scene2
from scene4.scene4_traffic import set_traffic_scene4
from scene5.scene5_traffic import set_traffic_scene5
from scene6.scene6_traffic import set_traffic_scene6
from scene6.scene6_props import PROPS_DICT
from scene7.scene7_traffic import set_traffic_scene7
from scene8.scene8_traffic import set_traffic_scene8
from scene9.scene9_traffic import set_traffic_scene9
from scene10.scene10_traffic import set_traffic_scene10
from scene3.scene3_traffic import set_traffic_scene3
from ego_vehicle import mount_sensors   
from ego_vehicle import carla_to_waymo_basis_4x4
from pose_buffer import *
from spawn_props import set_props
FPS = 10
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--log_path",
        required=True,
        help="Path to existing log file or where it should be saved"
    )

    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

args = parse_args()
if not os.path.exists(args.config):
    raise FileNotFoundError(f"Config not found: {args.config}")

recording_path = args.log_path
cfg = load_config(args.config)
world_dict = {
    'scene1': "Town01",
    'scene2': "Town10HD",
    'scene3': "Town03",
    'scene4': "Town04",
    'scene5': "Town02",
    'scene6': "Town02",
    'scene7': "Town10HD",
    'scene8': "Town05",
    'scene9': "Town02",
    'scene10': "Town04"
}
print("Loaded config:")
print(cfg)
scene_name = cfg['scene']
print("Working with scene: " + str(scene_name))
client = carla.Client("localhost", 2000)
#client.set_timeout(10.0)
world = client.get_world()
town = world_dict[scene_name]
world = client.load_world(town)

### set to synchronos mode
original = world.get_settings()
settings = world.get_settings()

settings.synchronous_mode = True
settings.fixed_delta_seconds = 1.0 / FPS
world.apply_settings(settings)

modus = cfg['modus']
weather_name = cfg['weather']
weather = getattr(carla.WeatherParameters, weather_name)
if modus == 'recording':
    print("Inside recording modus")
    client.start_recorder(recording_path)
    blueprints = world.get_blueprint_library()

    ### set weather
    #ClearNoon#ClearNight#MidRainSunset#ClearSunset#ClearNoon#HardRainNight
    world.set_weather(weather)
    
    if scene_name == 'scene1':
        set_traffic_scene1(blueprints, client, world, cfg)
            
    elif scene_name == 'scene2':
        set_traffic_scene2(blueprints, client, world, cfg)

    elif scene_name == 'scene3':
        set_traffic_scene3(blueprints, client, world, cfg)

    elif scene_name == 'scene4':
        set_traffic_scene4(blueprints, client, world, cfg)

    elif scene_name == 'scene5':
        set_traffic_scene5(blueprints, client, world, cfg)

    elif scene_name == 'scene6':
        set_props(blueprints, client, world, PROPS_DICT)
        set_traffic_scene6(blueprints, client, world, cfg)
    
    elif scene_name == 'scene7':
        set_traffic_scene7(blueprints, client, world, cfg)

    elif scene_name == 'scene8':
        set_traffic_scene8(blueprints, client, world, cfg)

    elif scene_name == 'scene9':
        set_traffic_scene9(blueprints, client, world, cfg)

    elif scene_name == 'scene10':
        set_traffic_scene10(blueprints, client, world, cfg)
   

elif modus == 'replaying':
    print("Inside replaying modus")
    client.replay_file(recording_path, 0, 0, 0)
    ### set weather
    world.set_weather(weather)
    ego_vehicle = None
    while ego_vehicle is None:
        world.tick()
        for v in world.get_actors().filter("*vehicle*"):
            if v.attributes.get("role_name") == "ego":
                ego_vehicle = v
                break
    print("Ego detected in replay.")
    ego_cams, ego_sky_cams, ego_lidars = mount_sensors(cfg, world, ego_vehicle)
    try:
        while True:
            world.tick()
            snapshot = world.get_snapshot()
            frame = snapshot.frame

            if ego_vehicle is not None:

                actor_snapshot = snapshot.find(ego_vehicle.id)

                if actor_snapshot is not None:

                    T_wv = np.array(actor_snapshot.get_transform().get_matrix(), dtype=np.float64)
                    #T_wv = np.linalg.inv(T_wv)#test
                    T_wv = carla_to_waymo_basis_4x4(T_wv)

                    store_pose(frame, T_wv)
    except KeyboardInterrupt:
        print("Replay stopped.")




