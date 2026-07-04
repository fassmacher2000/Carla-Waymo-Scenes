### Placing pedestrains and let them move
### People are specified in specific scene folder
import random
import carla
import math
import carla
import random
import time
import numpy as np
from PIL import Image

def set_pedestrians(blueprints, client, world, walkers_dict):

    walker_controller_bp = world.get_blueprint_library().find('controller.ai.walker')

    walkers = []
    controllers = []

    for walker_key, walker_data in walkers_dict.items():
        print("Spawning: " + walker_key)
        walker_bp = blueprints.find(walker_data["blueprint"])
        x, y, z = walker_data["location"]
        location = carla.Location(x=x, y=y, z=z) 
        x, y, z = walker_data["rotation"]
        rotation = carla.Rotation(pitch=x, yaw=y, roll=z) 
        transform = carla.Transform(location, rotation)
        
        walker = world.spawn_actor(walker_bp, transform)
        walkers.append(walker)
    
        walker_controller_actor = world.spawn_actor(
            walker_controller_bp,
            carla.Transform(),
            attach_to = walker  
        )
        controllers.append(walker_controller_actor)

    world.tick()

    for controller, walker_key in zip(controllers, walkers_dict.keys()):
        walker_data = walkers_dict[walker_key]

        x, y, z = walker_data["target"]
        target = carla.Location(x=x, y=y, z=z)

        controller.start()
        controller.go_to_location(target)
        controller.set_max_speed(1.4)
    
    return walkers, controllers
