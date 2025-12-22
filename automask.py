import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Any
from torchvision.ops import batched_nms
import time
import random
import cv2

# --- Helper Functions ---

def build_point_grid(points_per_side: int) -> np.ndarray:
    """Generates a grid of points normalized to [0,1]x[0,1]."""
    offset = 1 / (2 * points_per_side)
    points_one_side = np.linspace(offset, 1 - offset, points_per_side)
    points_x = np.tile(points_one_side[None, :], (points_per_side, 1))
    points_y = np.tile(points_one_side[:, None], (1, points_per_side))
    points = np.stack([points_x, points_y], axis=-1).reshape(-1, 2)
    return points

def batched_mask_to_box(masks: torch.Tensor) -> torch.Tensor:
    """
    Calculates boxes in XYXY format around masks. Returns [0,0,0,0] for empty masks.
    
    Args:
      masks (torch.Tensor): A bool tensor of shape (N, H, W).
      
    Returns:
      torch.Tensor: A float tensor of shape (N, 4) with bounding boxes.
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    # Find the y-coordinates of the top and bottom edges
    y_any = masks.any(dim=2)
    y_min = torch.argmax(y_any.int(), dim=1)
    y_max = masks.shape[1] - 1 - torch.argmax(y_any.flip(dims=[1]).int(), dim=1)

    # Find the x-coordinates of the left and right edges
    x_any = masks.any(dim=1)
    x_min = torch.argmax(x_any.int(), dim=1)
    x_max = masks.shape[2] - 1 - torch.argmax(x_any.flip(dims=[1]).int(), dim=1)

    # Handle empty masks
    empty_mask_idx = ~y_any.any(dim=1)
    y_min[empty_mask_idx] = 0
    y_max[empty_mask_idx] = 0
    x_min[empty_mask_idx] = 0
    x_max[empty_mask_idx] = 0

    boxes = torch.stack([x_min, y_min, x_max + 1, y_max + 1], dim=1)
    return boxes

def box_xyxy_to_xywh(box_xyxy: torch.Tensor) -> torch.Tensor:
    """Converts a bounding box from (x1, y1, x2, y2) to (x, y, w, h) format."""
    box_xywh = box_xyxy.clone()
    box_xywh[:, 2] = box_xywh[:, 2] - box_xywh[:, 0]
    box_xywh[:, 3] = box_xywh[:, 3] - box_xywh[:, 1]
    return box_xywh

# --- Main Class ---

class CustomAutomaticMaskGenerator:
    def __init__(
        self,
        model,
        points_per_side: int = 16,
    ):
        """
        A custom automatic mask generator that iterates through a grid of points
        for a model with a specific `forward(hsi, rgb, points)` signature.

        Args:
            model: The custom segmentation model (e.g., your SAMSAPrompted_tiny instance).
            points_per_side (int): The number of points to sample along one side of the image.
                                   Total points will be points_per_side**2.
            box_nms_thresh (float): The box IoU cutoff for non-maximal suppression.
            min_mask_region_area (int): Minimum area in pixels for a mask to be kept.
        """
        super().__init__()
        self.model = model
        self.points_per_side = points_per_side
        self.point_grid = build_point_grid(self.points_per_side)

    @torch.no_grad()
    def generate(self, hsi: torch.Tensor, rgb: Image.Image) -> torch.Tensor:
        """
        Generates masks for the entire image and returns them as a single tensor (N, H, W).

        Args:
            hsi (torch.Tensor): Hyperspectral image data.
            rgb (Image.Image): RGB image.

        Returns:
            torch.Tensor: Tensor of shape (N, H, W) with binary masks.
        """
        original_w, original_h = rgb.size
        device = hsi.device

        # 1. Scale point grid to image size
        scaled_points = self.point_grid * np.array([original_w, original_h])
        scaled_points = scaled_points.astype(int)

        # 2. Loop through points and generate masks
        all_masks = []
        for i, point in enumerate(scaled_points):
            point_prompt = [(point[1], point[0])]  # (y, x) format
            mask = self.model(hsi=hsi, rgb=rgb, points=point_prompt)
            all_masks.append(mask.cpu())

        if not all_masks:
            print("No valid masks were generated.")
            return torch.zeros((0, original_h, original_w), dtype=torch.bool, device=device)

        # 3. Stack masks
        masks_tensor = torch.stack(all_masks)

        return masks_tensor  # shape (N, H, W)

def masks_to_clean_overlay(rgb, masks, alpha=0.5, borders=True):
    """
    Create a clean overlay of binary masks on an RGB image, preserving fidelity.

    Args:
        rgb: numpy array (H, W, 3), uint8 or float [0-255]
        masks: numpy array (N, H, W), binary masks
        alpha: float, transparency for masks
        borders: bool, draw mask borders

    Returns:
        overlay: numpy array (H, W, 3), RGB image with masks overlaid
    """
    rgb = rgb.copy()
    H, W = rgb.shape[:2]
    N = masks.shape[0]

    # Sort masks by area (largest first)
    areas = masks.reshape(N, -1).sum(axis=1)
    sorted_indices = np.argsort(-areas)

    for i in sorted_indices:
        mask = masks[i].astype(bool)
        if mask.sum() == 0:
            continue  # skip empty masks

        # Random color
        color = np.array([random.randint(0, 255) for _ in range(3)], dtype=np.uint8)

        # Create mask layer
        colored_mask = np.zeros_like(rgb, dtype=np.uint8)
        for c in range(3):
            colored_mask[..., c] = mask * color[c]

        # Alpha blending per mask
        rgb = np.where(mask[..., None], ((1 - alpha) * rgb + alpha * colored_mask).astype(np.uint8), rgb)

        # Draw borders if requested
        if borders:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, (0, 0, 255), 1)  # red borders

    return rgb

if __name__ == "__main__":
    import main
    import inspect
    import cv2
    # --- Setup ---
    hparams = main.parser()
    trainer, model = main.load_trainer_model(hparams)
    trainer.prepare()
    test_dataset = trainer.test_datasets[0]
    x, label, rgb, label_rgb = trainer.unpack_dataset(test_dataset[0])

    if inspect.isclass(model):
        print("Model was loaded as a class type. Instantiating now...")
        model = model()

    if hparams.get('from_pretrained', False):
        pretrained_model_path = hparams.get("weight_path")
        model.load_model_from_path(path=pretrained_model_path)
    # --- Import automask ---
    from automask import CustomAutomaticMaskGenerator
    custom_amg = CustomAutomaticMaskGenerator(model=model, points_per_side=32)
    # N, H, W
    masks = custom_amg.generate(hsi=x, rgb=Image.fromarray(rgb))
    overlay_image = masks_to_clean_overlay(rgb, .8, alpha=0.4, borders=True)

    # cv2.imwrite("segmentation_overlay.png", cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR))

