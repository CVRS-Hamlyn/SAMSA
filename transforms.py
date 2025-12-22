import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import random


def standard_pipeline(
    x: torch.tensor,
    rgb: np.array,
    y: torch.tensor,
    label_rgb: np.array,
    stage: str = None,
):
    """
    Apply transformations only to the RGB portion of the data while maintaining
    consistency with the HSI and ground truth data.

    Args:
        x (torch.tensor): HSI image of shape (C, H, W)
        rgb (np.array): RGB image as numpy array
        y (torch.tensor): Ground truth mask of shape (H, W)

    Returns:
        tuple: (transformed_x, transformed_rgb, transformed_y)
    """
    if stage != "train":
        return x, rgb, y, label_rgb
    # Convert RGB numpy array to PIL Image for transformations
    rgb_pil = Image.fromarray(rgb.astype("uint8"))

    # Define random transformation parameters
    brightness_factor = random.uniform(0.8, 1.2)
    contrast_factor = random.uniform(0.8, 1.2)
    saturation_factor = random.uniform(0.8, 1.2)
    hue_factor = random.uniform(0, 0.1)

    # Create transformation pipeline
    color_jitter = transforms.ColorJitter(
        brightness=brightness_factor,
        contrast=contrast_factor,
        saturation=saturation_factor,
        hue=hue_factor,
    )

    # Random horizontal flip with 50% probability
    should_flip = random.random() > 0.5

    # Apply color transformations to RGB
    transformed_rgb_pil = color_jitter(rgb_pil)

    # Convert back to numpy array
    transformed_rgb = np.array(transformed_rgb_pil)

    if should_flip:
        # Flip RGB
        transformed_rgb = np.fliplr(transformed_rgb)
        # flip label
        label_rgb = np.fliplr(label_rgb)
        # Flip HSI
        x = torch.flip(x, dims=[2])
        # Flip ground truth
        y = torch.flip(y, dims=[1])

    # Random rotation (90, 180, or 270 degrees)
    rotation_angle = random.choice([0, 90, 180, 270])
    if rotation_angle != 0:
        # Rotate RGB
        transformed_rgb = np.rot90(transformed_rgb, k=rotation_angle // 90)
        # Rotate Label
        label_rgb = np.rot90(label_rgb, k=rotation_angle // 90)
        # Rotate HSI (need to handle channels)
        x = torch.rot90(x, k=rotation_angle // 90, dims=[1, 2])
        # Rotate ground truth
        y = torch.rot90(y, k=rotation_angle // 90, dims=[0, 1])

    # Random Gaussian noise to RGB
    noise_factor = random.uniform(0, 25)
    if noise_factor > 0:
        noise = np.random.normal(0, noise_factor, transformed_rgb.shape)
        transformed_rgb = np.clip(transformed_rgb + noise, 0, 255).astype(np.uint8)

    # Random gamma correction
    gamma = random.uniform(0.8, 1.2)
    gamma_table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(
        np.uint8
    )
    transformed_rgb = gamma_table[transformed_rgb]

    return x, transformed_rgb, y, label_rgb


def center_crop_pipeline(
    x: torch.tensor,
    rgb: np.array,
    y: torch.tensor,
    label_rgb: np.array,
    stage: str = None,
):
    """
    Center crop HSI, RGB, ground truth, and optional label_rgb to 1024x1024.

    Args:
        x (torch.tensor): HSI image of shape (C, H, W)
        rgb (np.array): RGB image as numpy array of shape (H, W, 3)
        y (torch.tensor): Ground truth mask of shape (H, W)
        label_rgb (np.array, optional): Label RGB image as numpy array

    Returns:
        tuple: (cropped_x, cropped_rgb, cropped_y, cropped_label_rgb)
    """
    crop_size = 1024

    # Get dimensions
    _, h, w = x.shape  # HSI dimensions
    rgb_h, rgb_w, _ = rgb.shape  # RGB dimensions
    y_h, y_w = y.shape  # Ground truth dimensions

    # Calculate crop coordinates
    top_x = (h - crop_size) // 2
    left_x = (w - crop_size) // 2

    # Crop HSI (handle channels)
    x_cropped = x[:, top_x : top_x + crop_size, left_x : left_x + crop_size]

    # Crop RGB
    top_rgb = (rgb_h - crop_size) // 2
    left_rgb = (rgb_w - crop_size) // 2
    rgb_cropped = rgb[top_rgb : top_rgb + crop_size, left_rgb : left_rgb + crop_size]

    # Crop ground truth
    top_y = (y_h - crop_size) // 2
    left_y = (y_w - crop_size) // 2
    y_cropped = y[top_y : top_y + crop_size, left_y : left_y + crop_size]

    # Crop label_rgb if provided
    if label_rgb is not None:
        label_rgb_cropped = label_rgb[
            top_rgb : top_rgb + crop_size, left_rgb : left_rgb + crop_size
        ]

    return x_cropped, rgb_cropped, y_cropped, label_rgb_cropped


def center_crop_standard_pipeline(
    x: torch.tensor,
    rgb: np.array,
    y: torch.tensor,
    label_rgb: np.array,
    stage: str = None,
):
    x, rgb, y, label_rgb = center_crop_pipeline(x, rgb, y, label_rgb, stage=stage)
    return standard_pipeline(x, rgb, y, label_rgb, stage=stage)


def choose_transforms(transform: str | None):
    if not transform:
        return None
    if transform == "standard":
        return standard_pipeline
