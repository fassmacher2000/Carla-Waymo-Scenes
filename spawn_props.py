### This file is for spawning and placing props

import random
import carla
import math
import carla
import random
import time
import numpy as np
from PIL import Image

def set_props(blueprints, client, world, props_dict):
    print(props_dict)
    for prop_key, prop_data in props_dict.items():
        prop_bp = blueprints.find(prop_data["blueprint"])
        x, y, z = prop_data["location"]
        location = carla.Location(x=x, y=y, z=z) 
        x, y, z = prop_data["rotation"]
        rotation = carla.Rotation(pitch=x, yaw=y, roll=z)
        transform = carla.Transform(location, rotation)
        prop = world.spawn_actor(prop_bp, transform)

    print("props spawned sucesfully")