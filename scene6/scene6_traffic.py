### This file is for spawning and moving them (except for ego vehicle)
import random
import carla
import math
import carla
import random
import time
import numpy as np
import sys, os
from PIL import Image
from pathlib import Path
sys.path.append(os.path.abspath(".."))
from ego_vehicle import construct_ego_vehicle
from pose_buffer import store_pose
from spawn_people import set_pedestrians
from scene6.scene6_people import WALKERS_DICT

### two helper function for recording ego positions
def carla_to_waymo_basis_4x4(T):
    M = np.diag([1.0, -1.0, 1.0, 1.0])
    return M @ T @ M

def set_traffic_scene6(blueprints, client, world, cfg):
    print("inside set traffic")
    ### Liste mit möglichen Autos -> Nur welche mit Licht
    vehicle_lst = ["vehicle.nissan.patrol_2021", "vehicle.mini.cooper_s_2021", "vehicle.mercedes.coupe_2020", "vehicle.ford.crown", "vehicle.dodge.charger_2020", "vehicle.mercedes.sprinter", "vehicle.volkswagen.t2_2021"]

    spawn_points = world.get_map().get_spawn_points()

    ### Initialisierung traffic manager
    traffic_manager = client.get_trafficmanager()
    traffic_manager.set_synchronous_mode(True)

    # Set a seed so behaviour can be repeated if necessary
    traffic_manager.set_random_device_seed(0)
    random.seed(0)


    ### damit kann man die route festlegen entlang der waypoints(hier spawnpoints)
        # Route 1 ego spur
    spawn_point_1 =  spawn_points[36]
    # Create route 1 from the chosen spawn points
    route_1_indices = [8]#[37, 35, 30, 32, 83, 55]
    route_1 = []
    for ind in route_1_indices:
        route_1.append(spawn_points[ind].location)

    
    # Print spawnpoints
    world.debug.draw_string(spawn_point_1.location, 'Spawn point 1', life_time=30, color=carla.Color(255,0,0))
    
    for ind in route_1_indices:
        spawn_points[ind].location
        world.debug.draw_string(spawn_points[ind].location, str(ind), life_time=60, color=carla.Color(255,0,0))

 
    # Set delay to create gap between spawn times
    spawn_delay = 10
    counter = spawn_delay

    # Set max vehicles (set smaller for low hardward spec)
    max_vehicles = 15
    # Alternate between spawn points
    alt = 0
    ego_vehicle_placement = 0

    spawn_points = world.get_map().get_spawn_points()
    ego_vehicle = None
    ego_cams = []
    NUM_FRAMES = 0
    walkers_dict = WALKERS_DICT
    pedestrians_initialized = False
    while True:
        world.tick()
        ### for recording ego positions once ego vehicle is spawned
        if not pedestrians_initialized:
            walkers, controllers = set_pedestrians(blueprints, client, world, walkers_dict)
            pedestrians_initialized = True

        snapshot = world.get_snapshot()
        frame = snapshot.frame

        if ego_vehicle is not None:

            actor_snapshot = snapshot.find(ego_vehicle.id)

            if actor_snapshot is not None:

                T_wv = np.array(actor_snapshot.get_transform().get_matrix(), dtype=np.float64)

                T_wv = carla_to_waymo_basis_4x4(T_wv)

                store_pose(frame, T_wv)


     
        #NUM_FRAMES +=1
        #print("Num frames: " + str(NUM_FRAMES))
        n_vehicles = len(world.get_actors().filter('*vehicle*'))
        vehicle_bp_choice = random.choice(vehicle_lst)
        vehicle_bp = blueprints.find(vehicle_bp_choice)

        ### Spawn vehicle only after delay
        if counter == spawn_delay and n_vehicles < max_vehicles:
            print("value of alt bevor Routenauswahl: " + str(alt))
            # Alternate spawn points
            if ego_vehicle_placement!= 4:
                #vehicle_bp_vw = blueprints.find("vehicle.ford.ambulance") 
                vehicle = world.try_spawn_actor(vehicle_bp, spawn_point_1)
                #print("route 1 gewählt")
            
            if ego_vehicle_placement == 4:
                print("placing ego vehcile ...")
                spawn_point_tmp = spawn_points[33]
                ego_vehicle, ego_cams, sky_cams, ego_lidars = construct_ego_vehicle(traffic_manager, world, cfg, route_1, spawn_point_tmp)
                
            if vehicle and ego_vehicle_placement!= 18: # IF vehicle is succesfully spawned
                vehicle.set_autopilot(True) # Give TM control over vehicle
                print("erfolgreich gespawnt" + str(alt) )
                # Set parameters of TM vehicle control, we don't want lane changes
                traffic_manager.update_vehicle_lights(vehicle, True)
                traffic_manager.random_left_lanechange_percentage(vehicle, 0)
                traffic_manager.random_right_lanechange_percentage(vehicle, 0)
                traffic_manager.auto_lane_change(vehicle, False)

                
                traffic_manager.set_path(vehicle, route_1)
                    #alt = 2
          
            
                
                vehicle = None

            
            ego_vehicle_placement += 1
            #print("alt wert vor change: " + str(alt))
         
            #print("alt nach modulu: " + str(alt))
        

            counter -= 1
        elif counter > 0:
            counter -= 1
        elif counter == 0:
            counter = spawn_delay

