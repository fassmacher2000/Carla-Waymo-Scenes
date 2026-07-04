#!/bin/bash
set -e
echo "Starting training jobs..."
date

scene_name="scene1"
weather="ClearNight"
id="13"

python configs/generate_configs.py --scene_name "$scene_name" --weather "$weather" --id "$id" --mode "recording"

for config in configs/"$scene_name"/*.yaml; do
    python main_carla_waymo_scenes.py --config "$config" --log_path "/media/raid/leonie/carla_final_scenes/scene1.log"
done 

echo "All jobs finished."
date