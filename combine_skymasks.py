import os
import cv2
import numpy as np
import argparse
from pathlib import Path
import shutil
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--carla_dir",
        required=True,
        help="Path to Carla skymasks"
    )
    parser.add_argument(
        "--dino_dir",
        required=True,
        help="Path to dino skymasks"
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Path to where combined skymasks should be saved"
    )

    return parser.parse_args()

args = parse_args()
carla_mask_path = Path(args.carla_dir)
dino_mask_path = Path(args.dino_dir)
output_path = Path(args.out_dir)


def combine_sky_masks(carla_mask_path, dino_mask_path, output_path, min_ratio=0.001):
    # Load masks as grayscale
    carla = cv2.imread(carla_mask_path, cv2.IMREAD_GRAYSCALE)
    dino  = cv2.imread(dino_mask_path, cv2.IMREAD_GRAYSCALE)

    if not os.path.exists(dino_mask_path):
        print("Pfad existiert nicht")
    if carla is None:
        raise ValueError("Failed to load one of the masks Carla")
    if dino is None:
        raise ValueError("Failed to load one of the masks Dino")
    # Binarize just in case
    carla_bin = (carla > 0).astype(np.uint8)
    dino_bin  = (dino > 0).astype(np.uint8)

    # Check if CARLA sees any sky
    sky_ratio = carla_bin.sum() / carla_bin.size

    if sky_ratio < min_ratio:
        # No sky → trust CARLA
        final_mask = carla
    else:
        # Sky exists → trust DINO
        final_mask = dino

    # Save as 0 / 255
    #final_mask = final_mask * 255
    cv2.imwrite(output_path, final_mask)


#combine_sky_masks(
#    carla_mask_path="scene1/001_sky/000000_1.png",
#    dino_mask_path="../001/sky_mask/000000_1.png",
#    output_path="0001234.png"
#)
def process_sequence(carla_dir, dino_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for fname in sorted(os.listdir(carla_dir)):
        if not fname.endswith(".png"):
            continue

        dino_fname = os.path.splitext(fname)[0] + ".jpg"

        combine_sky_masks(
            os.path.join(carla_dir, fname),
            os.path.join(dino_dir, dino_fname),
            os.path.join(out_dir, fname),
        )

process_sequence(carla_mask_path, dino_mask_path, output_path)

shutil.move(
    carla_mask_path,
    os.path.join(os.path.dirname(carla_mask_path), "carla_sky_masks")
)

shutil.move(
    dino_mask_path,
    os.path.join(os.path.dirname(dino_mask_path), "dino_sky_masks")
)

shutil.move(
    output_path,
    os.path.join(os.path.dirname(output_path), "sky_masks")
)

print("finish")
#process_sequence("/media/raid/leonie/carla_final_scenes/emernerf/001_13_clear_noon/sky_masks/", "/media/raid/leonie/carla_final_scenes/emernerf/001_13_clear_noon/sky_mask/", "sky_combined_2/")