# Carla_waymo_scenes

Record scenes in Carla that have the same sensors(amount, positon, modality) as waymo.
Prerequisite: You need a running version of CARLA. Prebuild is fine.

It happens in two steps:
## :one: Recording raw data 
Locate recording.sh file and adapt to your needs.
scene_name can be between scene1 and scene10.
For weather Carla weather parameters can be selected for example:
- ClearNoon
- ClearNight
- MidRainSunset
- ClearSunset
- ClearNoon
- HardRainNight

All needed configs for this scene are being generated automatically and recording will be executed.
Ensure Carla is running!
```
./recording.sh
```

If you want to try out just a subset of sensors check out [example_config.yaml](configs/example_config.yaml).


## :two: Process data
To bring the recorded data in the right shape to actually work with the models you need to process it.
Depending on which model you want to use run one of the following:

### EmerNeRF

```
python3 process_emernerf_data.py --input_dir /PATH_TO_INPUT_DIR --output_dir /PATH_TO_OUTPUT_DIR --scene_name SCENE_NAME

```

### S3 Gaussian and Coda-4DGS

```
python3 process_s3_gaussian_data.py --input_dir /PATH_TO_INPUT_DIR --output_dir /PATH_TO_OUTPUT_DIR --scene_name SCENE_NAME

```

Afterwards use the skymasks-script using DINO provided by street-gaussian:
```
python script/waymo/generate_sky_mask.py --datadir DATA_DIR --sam_checkpoint SAM_CKPT
```
Then run:
```
python3 combine_skymasks.py
```
