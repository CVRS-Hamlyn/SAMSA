import argparse
import os
from tqdm import tqdm
from msi_codes import op_codes, label_mapping, color_mapping, index_to_label
import torch
import shutil
import re
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import json
import cv2
import sys

sys.path.insert(1, os.path.join(sys.path[0], ".."))
from utils import load_json
from sklearn.model_selection import GroupKFold, train_test_split


def load_hyperspectral_stack(directory_path):
    """
    Load a hyperspectral image stack from PNG files named by wavelength.

    Args:
        directory_path (str): Path to directory containing PNG files named by wavelength (e.g., '450.png')

    Returns:
        tuple: (numpy array of shape (C, H, W), list of wavelengths)

    Example:
        image_stack, wavelengths = load_hyperspectral_stack('./hyperspectral_images/')
    """
    # Get only PNG files with numeric names (e.g., "720.png", "450.png")
    png_files = [
        f
        for f in os.listdir(directory_path)
        if f.lower().endswith(".png")
        and not f.startswith("_")
        and not f.startswith("._")
        and f[:-4].isdigit()
    ]  # Check if everything before .png is a number

    if not png_files:
        raise ValueError(f"No PNG files found in {directory_path}")

    # Extract wavelengths from filenames and create (wavelength, filename) pairs
    wavelength_files = []
    for filename in png_files:
        # Extract number from filename using regex
        match = re.search(r"(\d+(?:\.\d+)?)", filename)
        if match:
            wavelength = float(match.group(1))
            wavelength_files.append((wavelength, filename))

    # Sort by wavelength
    wavelength_files.sort(key=lambda x: x[0])

    # Separate sorted wavelengths and filenames
    wavelengths = [w for w, _ in wavelength_files]
    sorted_files = [f for _, f in wavelength_files]

    # Load first image to get dimensions
    first_image = Image.open(os.path.join(directory_path, sorted_files[0]))
    width, height = first_image.size  # PIL.Image.size returns (width, height)

    # Initialize numpy array for the image stack
    num_channels = len(sorted_files)
    image_stack = np.zeros(
        (num_channels, height, width), dtype=np.float32
    )  # numpy uses (channels, height, width)

    # Load each image into the stack
    for idx, filename in enumerate(sorted_files):
        image_path = os.path.join(directory_path, filename)
        with Image.open(image_path) as img:
            # Convert to grayscale if not already
            if img.mode != "L":
                img = img.convert("L")
            # Convert to numpy array
            image_stack[idx] = np.array(img, dtype=np.float32)

    return image_stack, wavelengths


def create_segmentation_map(points, label_value, image_shape):
    """
    Create a semantic segmentation map from polygon points.

    Args:
        points (list): List of points [[x1,y1], [x2,y2], ...] defining the polygon
        label_value (int): Label value for the segmentation
        image_shape (tuple): Shape of the output image (height, width)

    Returns:
        numpy.ndarray: Binary mask with the polygon filled with the label value
    """
    # Convert points to numpy array with integer coordinates
    points = np.array(points, dtype=np.int32)

    # Create empty mask
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Draw filled polygon
    cv2.fillPoly(mask, [points], label_value)

    return mask


def create_vessel_map(points, label_value, image_shape, thickness=18):
    """
    Create a semantic segmentation map for blood vessels using points and line thickness.

    Args:
        points (list): List of points [[x1,y1], [x2,y2], ...] defining the vessel path
        label_value (int): Label value for the segmentation
        image_shape (tuple): Shape of the output image (height, width)
        thickness (int): Thickness of the vessel line in pixels

    Returns:
        numpy.ndarray: Binary mask with the vessel drawn with the label value
    """
    # Convert points to numpy array with integer coordinates
    points = np.array(points, dtype=np.int32)

    # Create empty mask
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Draw lines between consecutive points
    for i in range(len(points) - 1):
        pt1 = tuple(points[i])
        pt2 = tuple(points[i + 1])
        cv2.line(mask, pt1, pt2, label_value, thickness=thickness)

    return mask


def segmentation_to_rgb(segmentation_map, c_map):
    """
    Convert a segmentation map to RGB using the color mapping
    Args:
        segmentation_map: [H, W] array with label indices
        color_mapping: dict mapping label indices to RGB tuples
    Returns:
        rgb_map: [H, W, 3] array with RGB colors
    """
    # Create empty RGB array
    h, w = segmentation_map.shape
    rgb_map = np.zeros((h, w, 3), dtype=np.uint8)

    # Fill in colors for each label
    for label_idx, color in c_map.items():
        mask = segmentation_map == label_idx
        rgb_map[mask] = color

    return rgb_map


def create_nested_5fold_split(op_codes, data_dir=None):
    # List of operations (each representing a patient)
    operations = list(op_codes.keys())

    # Using GroupKFold to ensure that each patient (operation) is used only in one test fold
    gkf = GroupKFold(n_splits=5)

    fold_splits = {}
    # Each operation is its own group since you don't want to mix fields across folds
    groups = operations

    for fold_idx, (train_val_idx, test_idx) in enumerate(
        gkf.split(operations, groups=groups)
    ):
        # Outer test operations (unique to this fold)
        test_ops = [operations[i] for i in test_idx]

        # The rest will be used for training and validation
        train_val_ops = [operations[i] for i in train_val_idx]
        # Use train_test_split to carve out a validation set (e.g., 20% of train_val)
        train_ops, val_ops = train_test_split(
            train_val_ops, test_size=0.25, random_state=fold_idx
        )

        # Create the operation-field combinations
        if data_dir:
            train_op_fields = [
                os.path.join(data_dir, f"{op}/{field}")
                for op in train_ops
                for field in op_codes[op].keys()
            ]
            val_op_fields = [
                os.path.join(data_dir, f"{op}/{field}")
                for op in val_ops
                for field in op_codes[op].keys()
            ]
            test_op_fields = [
                os.path.join(data_dir, f"{op}/{field}")
                for op in test_ops
                for field in op_codes[op].keys()
            ]
        else:
            train_op_fields = [
                f"{op}/{field}" for op in train_ops for field in op_codes[op].keys()
            ]
            val_op_fields = [
                f"{op}/{field}" for op in val_ops for field in op_codes[op].keys()
            ]
            test_op_fields = [
                f"{op}/{field}" for op in test_ops for field in op_codes[op].keys()
            ]

        fold_splits[f"fold_{fold_idx}"] = {
            "train": train_op_fields,
            "val": val_op_fields,
            "test": test_op_fields,
        }

    return fold_splits


if __name__ == "__main__":
    # argparse
    parser = argparse.ArgumentParser(
        prog="HIB preprocessor", description="Pre-processes the HIB data"
    )
    parser.add_argument(
        "--dataset_directory",
        help="Directory of dataset",
        default="/home/tay/Documents/datasets/Registered data/",
        required=False,
    )
    parser.add_argument("--just_json", action="store_true")
    args = parser.parse_args()

    data_dir = args.dataset_directory
    # make sure dirs exist
    assert os.path.isdir(args.dataset_directory), args.dataset_directory
    # collate paths
    collated_path = os.path.join(args.dataset_directory, "collated/")
    if not args.just_json:
        print("Creating collation...")
        os.makedirs(collated_path, exist_ok=False)
        for op, fields in tqdm(op_codes.items()):
            for field_name, field in fields.items():
                field_dir = os.path.join(data_dir, op, field_name)
                new_path = os.path.join(collated_path, op, field_name)
                os.makedirs(new_path, exist_ok=False)

                # firstly copy over JPG
                rgb_path = os.path.join(field_dir, field["rgb"])
                shutil.copy(rgb_path, os.path.join(new_path, "rgb.jpg"))

                # copy over hsi_psuedo_rgb
                psuedo_rgb_path = os.path.join(field_dir, field["hsi_dir"], "rgb.png")
                shutil.copy(psuedo_rgb_path, os.path.join(new_path, "psuedo_rgb.png"))

                # secondly we load hsi
                hsi_dir = os.path.join(field_dir, field["hsi_dir"])
                # C, H, W
                image_stack, wavelengths = load_hyperspectral_stack(hsi_dir)
                c, h, w = image_stack.shape
                # calculate where hsi_max is zero

                where_data_mask = np.max(image_stack, axis=0) > 0
                where_data_mask_expanded = np.expand_dims(
                    where_data_mask, axis=0
                )  # (1, H, W)
                # l1_norm stack
                l1_norm = np.sum(np.abs(image_stack), axis=0, keepdims=True)
                # create zero mask
                l1_normed = np.zeros_like(image_stack)
                nonzero_mask = l1_norm > 0

                # Apply mask and division
                l1_normed[:, nonzero_mask[0]] = (
                    image_stack[:, nonzero_mask[0]] / l1_norm[:, nonzero_mask[0]]
                )
                # l1_normed[nonzero_mask] = image_stack[nonzero_mask] / l1_norm[nonzero_mask]

                # create torch
                torch_l1_normed = torch.from_numpy(l1_normed)  #  C, H, W
                # Check for NaNs in x
                if torch.isnan(torch_l1_normed).any():
                    raise Exception("Should not have NaNs")
                x_path = os.path.join(new_path, "x.pt")
                torch.save(torch_l1_normed, x_path)

                # create segmentation
                image_shape = (h, w)
                segmentation_map = np.zeros(image_shape, dtype=np.uint8)
                annotations = load_json(os.path.join(field_dir, field["annotation"]))
                segs = sorted(
                    annotations["shapes"], key=lambda x: x["label"] != "Blood vessel"
                )
                for class_dict in segs:
                    label = class_dict["label"]
                    points = class_dict["points"]
                    shape_type = class_dict["shape_type"]
                    label_value = label_mapping[label]

                    if label == "Blood vessel" and shape_type == "linestrip":
                        mask = create_vessel_map(points, label_value, image_shape)
                    elif label == "Veins" and shape_type == "linestrip":
                        mask = create_vessel_map(points, label_value, image_shape)
                    else:
                        if shape_type != "polygon":
                            raise Exception(
                                f"Can't not Polygon and not be Blood Vessel, {label}: {shape_type}"
                            )
                        mask = create_segmentation_map(points, label_value, image_shape)
                    # Update segmentation map with the new mask
                    segmentation_map = np.maximum(segmentation_map, mask)

                # make where no data unlabelled
                segmentation_map[~where_data_mask] = 0
                # create RGB segmentation
                rgb_image = segmentation_to_rgb(segmentation_map, color_mapping)
                pil_image = Image.fromarray(rgb_image).save(
                    os.path.join(new_path, "segmentation_rgb.png")
                )
                hsi_image = (
                    Image.fromarray(image_stack[14, :, :])
                    .convert("L")
                    .save(os.path.join(new_path, "middle_channel_hsi.png"))
                )

                # create figure
                x, y = (h // 2, w // 2)
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

                # Plot hyperspectral band
                im1 = ax1.imshow(image_stack[14, :, :], cmap="gray")
                ax1.scatter(y, x, marker="x", color="red", s=200)
                ax1.set_title(f"Hyperspectral Band {14}")
                ax1.axis("off")

                ax2.plot(
                    l1_normed[:, x, y], label=index_to_label[segmentation_map[x, y]]
                )
                ax2.set_title("Spectra")
                ax2.legend()

                ax3.imshow(segmentation_map)
                ax3.axis("off")
                # Adjust layout to prevent overlap
                plt.tight_layout()
                plt.savefig(os.path.join(new_path, "example.jpg"))
                plt.close()

                # save segmentation
                y = torch.from_numpy(segmentation_map)
                if torch.isnan(y).any():
                    raise Exception("Should not have NaNs")
                y_path = os.path.join(new_path, "y.pt")
                torch.save(y, y_path)

    # create json files
    splits = create_nested_5fold_split(op_codes, data_dir=collated_path)
    # save
    save_path = os.path.join(collated_path, "folds.json")
    with open(save_path, "w") as f:
        json.dump(splits, f)
