import sys

sys.path.append("/home/tay/Documents/segment-anything")
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import numpy as np
from typing import List, Tuple
import torch
from torchvision.ops.boxes import batched_nms, box_area
from sam2.utils.amg import (
    batch_iterator,
    batched_mask_to_box,
    calculate_stability_score,
    generate_crop_boxes,
    is_box_near_crop_edge,
    mask_to_rle_pytorch,
    MaskData,
    uncrop_boxes_xyxy,
    uncrop_masks,
    uncrop_points,
)


class BlankAMG(SAM2AutomaticMaskGenerator):
    def __init__(self, model, **kwargs):
        super().__init__(model=model, **kwargs)

    def _generate_masks(self, image: np.ndarray) -> MaskData:
        orig_size = image.shape[:2]
        crop_boxes, layer_idxs = generate_crop_boxes(
            orig_size, self.crop_n_layers, self.crop_overlap_ratio
        )

        # Iterate over image crops
        data = MaskData()
        for crop_box, layer_idx in zip(crop_boxes, layer_idxs):
            crop_data = self._process_crop(image, crop_box, layer_idx, orig_size)
            data.cat(crop_data)
        return data

    def _process_crop(
        self,
        image: np.ndarray,
        crop_box: List[int],
        crop_layer_idx: int,
        orig_size: Tuple[int, ...],
    ) -> MaskData:
        # Crop the image and calculate embeddings
        x0, y0, x1, y1 = crop_box
        cropped_im = image[y0:y1, x0:x1, :]
        cropped_im_size = cropped_im.shape[:2]
        self.predictor.set_image(cropped_im)

        # Get points for this crop
        points_scale = np.array(cropped_im_size)[None, ::-1]
        points_for_image = self.point_grids[crop_layer_idx] * points_scale

        # Generate masks for this crop in batches
        data = MaskData()
        for (points,) in batch_iterator(self.points_per_batch, points_for_image):
            batch_data = self._process_batch(
                points, cropped_im_size, crop_box, orig_size, normalize=True
            )
            data.cat(batch_data)
            del batch_data
        self.predictor.reset_predictor()

        # Return to the original image frame
        data["boxes"] = uncrop_boxes_xyxy(data["boxes"], crop_box)
        data["points"] = uncrop_points(data["points"], crop_box)
        data["crop_boxes"] = torch.tensor([crop_box for _ in range(len(data["rles"]))])

        return data

    def _process_batch(
        self,
        points: np.ndarray,
        im_size: Tuple[int, ...],
        crop_box: List[int],
        orig_size: Tuple[int, ...],
        normalize=False,
    ) -> MaskData:
        orig_h, orig_w = orig_size

        # Run model on this batch
        points = torch.as_tensor(
            points, dtype=torch.float32, device=self.predictor.device
        )
        in_points = self.predictor._transforms.transform_coords(
            points, normalize=normalize, orig_hw=im_size
        )
        in_labels = torch.ones(
            in_points.shape[0], dtype=torch.int, device=in_points.device
        )
        masks, iou_preds, low_res_masks = self.predictor._predict(
            in_points[:, None, :],
            in_labels[:, None],
            multimask_output=self.multimask_output,
            return_logits=True,
        )

        # Serialize predictions and store in MaskData
        data = MaskData(
            masks=masks.flatten(0, 1),
            iou_preds=iou_preds.flatten(0, 1),
            points=points.repeat_interleave(masks.shape[1], dim=0),
            low_res_masks=low_res_masks.flatten(0, 1),
        )
        del masks
        # Calculate and filter by stability score
        data["stability_score"] = calculate_stability_score(
            data["masks"], self.mask_threshold, self.stability_score_offset
        )

        # Threshold masks and calculate boxes
        data["masks"] = data["masks"] > self.mask_threshold
        data["boxes"] = batched_mask_to_box(data["masks"])

        # Compress to RLE
        data["masks"] = uncrop_masks(data["masks"], crop_box, orig_h, orig_w)
        data["rles"] = mask_to_rle_pytorch(data["masks"])
        del data["masks"]

        return data


class CustomAMG(SAM2AutomaticMaskGenerator):
    def __init__(
        self,
        model,
        mask_threshold=0.5,
        stability_score_thresh=0.5,
        box_nms_threshold=0.7,
        crop_nms_threshold=0.7,
        **kwargs,
    ):
        super().__init__(
            model=model,
            stability_score_thresh=stability_score_thresh,
            mask_threshold=mask_threshold,
            box_nms_thresh=box_nms_threshold,
            crop_nms_threshold=crop_nms_threshold,
            **kwargs,
        )

    def _generate_masks(self, image: np.ndarray) -> MaskData:
        orig_size = image.shape[:2]
        crop_boxes, layer_idxs = generate_crop_boxes(
            orig_size, self.crop_n_layers, self.crop_overlap_ratio
        )

        # Iterate over image crops
        data = MaskData()
        for crop_box, layer_idx in zip(crop_boxes, layer_idxs):
            crop_data = self._process_crop(image, crop_box, layer_idx, orig_size)
            data.cat(crop_data)

        # Remove duplicate masks between crops
        if len(crop_boxes) > 1:
            # Score masks using quality, not area
            scores = data["iou_preds"] * data["stability_score"]
            scores = scores.to(data["boxes"].device)

            keep_by_nms = batched_nms(
                data["boxes"].float(),
                scores,
                torch.zeros_like(data["boxes"][:, 0]),  # categories
                iou_threshold=self.crop_nms_thresh,  # Try 0.7–0.8
            )
            data.filter(keep_by_nms)

        data.to_numpy()
        return data

    def _process_crop(
        self,
        image: np.ndarray,
        crop_box: List[int],
        crop_layer_idx: int,
        orig_size: Tuple[int, ...],
    ) -> MaskData:
        x0, y0, x1, y1 = crop_box
        cropped_im = image[y0:y1, x0:x1, :]
        cropped_im_size = cropped_im.shape[:2]
        self.predictor.set_image(cropped_im)

        points_scale = np.array(cropped_im_size)[None, ::-1]
        points_for_image = self.point_grids[crop_layer_idx] * points_scale

        data = MaskData()
        for (points,) in batch_iterator(self.points_per_batch, points_for_image):
            batch_data = self._process_batch(
                points, cropped_im_size, crop_box, orig_size, normalize=True
            )
            data.cat(batch_data)
            del batch_data
        self.predictor.reset_predictor()

        # Use stability score + iou for in-crop NMS
        scores = data["iou_preds"] * data["stability_score"]
        keep_by_nms = batched_nms(
            data["boxes"].float(),
            scores,
            torch.zeros_like(data["boxes"][:, 0]),
            iou_threshold=self.box_nms_thresh,  # Try 0.7
        )
        data.filter(keep_by_nms)

        data["boxes"] = uncrop_boxes_xyxy(data["boxes"], crop_box)
        data["points"] = uncrop_points(data["points"], crop_box)
        data["crop_boxes"] = torch.tensor([crop_box for _ in range(len(data["rles"]))])

        return data

    def _process_batch(
        self,
        points: np.ndarray,
        im_size: Tuple[int, ...],
        crop_box: List[int],
        orig_size: Tuple[int, ...],
        normalize=False,
    ) -> MaskData:
        orig_h, orig_w = orig_size

        points = torch.as_tensor(
            points, dtype=torch.float32, device=self.predictor.device
        )
        in_points = self.predictor._transforms.transform_coords(
            points, normalize=normalize, orig_hw=im_size
        )
        in_labels = torch.ones(
            in_points.shape[0], dtype=torch.int, device=in_points.device
        )
        masks, iou_preds, low_res_masks = self.predictor._predict(
            in_points[:, None, :],
            in_labels[:, None],
            multimask_output=self.multimask_output,
            return_logits=True,
        )

        data = MaskData(
            masks=masks.flatten(0, 1),
            iou_preds=iou_preds.flatten(0, 1),
            points=points.repeat_interleave(masks.shape[1], dim=0),
            low_res_masks=low_res_masks.flatten(0, 1),
        )
        del masks

        if self.use_m2m:
            in_points = self.predictor._transforms.transform_coords(
                data["points"], normalize=normalize, orig_hw=im_size
            )
            labels = torch.ones(
                in_points.shape[0], dtype=torch.int, device=in_points.device
            )
            masks, ious = self.refine_with_m2m(
                in_points, labels, data["low_res_masks"], self.points_per_batch
            )
            data["masks"] = masks.squeeze(1)
            data["iou_preds"] = ious.squeeze(1)

        # Skip early IoU filtering – leave all masks in for now

        # Calculate stability score
        data["stability_score"] = calculate_stability_score(
            data["masks"], self.mask_threshold, self.stability_score_offset
        )

        # Optional: filter very unstable masks here
        if self.stability_score_thresh > 0.0:
            keep_mask = data["stability_score"] >= self.stability_score_thresh
            data.filter(keep_mask)

        # Threshold masks
        data["masks"] = data["masks"] > self.mask_threshold
        data["boxes"] = batched_mask_to_box(data["masks"])

        keep_mask = ~is_box_near_crop_edge(
            data["boxes"], crop_box, [0, 0, orig_w, orig_h]
        )
        if not torch.all(keep_mask):
            data.filter(keep_mask)

        # Compress to RLE
        data["masks"] = uncrop_masks(data["masks"], crop_box, orig_h, orig_w)
        data["rles"] = mask_to_rle_pytorch(data["masks"])
        del data["masks"]

        return data


import torch
import numpy as np
from typing import Dict, List, Any, Tuple, Optional


class SAM2LogitsMaskGenerator(SAM2AutomaticMaskGenerator):
    """
    Extension of SAM2AutomaticMaskGenerator that returns logits masks in NxHxW format.
    This simpler implementation focuses on a single crop and returns the raw logits.
    """

    def __init__(
        self,
        model,
        return_format: str = "logits",  # 'logits' or 'binary_masks'
        **kwargs,
    ) -> None:
        """
        Initialize the logits mask generator with the same parameters as SAM2AutomaticMaskGenerator.

        Arguments:
            model: The SAM 2 model to use for mask prediction.
            return_format: Format to return masks in - 'logits' for raw logits or 'binary_masks' for binary masks.
            **kwargs: All other arguments from SAM2AutomaticMaskGenerator.
        """
        super().__init__(model=model, **kwargs)
        self.return_format = return_format

    @torch.no_grad()
    def generate(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Generates mask logits for the given image in NxHxW format.
        Uses a single crop box (the entire image) for simplicity.

        Arguments:
            image (np.ndarray): The image to generate masks for, in HWC uint8 format.

        Returns:
            Dict containing:
                'masks': Tensor of shape (N, H, W) with N masks at original image resolution
                'iou_preds': Predicted IoU scores for each mask
                'points': Point coordinates used to generate each mask
        """
        # Set the image in the predictor
        self.predictor.set_image(image)

        # Get the image dimensions
        h, w = image.shape[:2]

        # Generate points for the grid across the entire image
        points_scale = np.array([h, w])[None, ::-1]
        points_for_image = self.point_grids[0] * points_scale  # Use first point grid

        # Lists to collect results
        all_masks = []
        all_iou_preds = []
        all_points = []

        # Process in batches
        for (points,) in batch_iterator(self.points_per_batch, points_for_image):
            # Convert points to tensor
            points_tensor = torch.as_tensor(
                points, dtype=torch.float32, device=self.predictor.device
            )

            # Create point labels (all foreground points)
            point_labels = torch.ones(
                points_tensor.shape[0], dtype=torch.int, device=points_tensor.device
            )

            # Prepare points for predictor input (add batch dimension)
            points_input = points_tensor[:, None, :]  # Shape: (batch, 1, 2)
            labels_input = point_labels[:, None]  # Shape: (batch, 1)

            # Run the predictor to get masks
            masks, iou_preds, _ = self.predictor.predict(
                point_coords=points_input,
                point_labels=labels_input,
                multimask_output=self.multimask_output,
                return_logits=True,
            )

            # Flatten batch and mask dimensions
            batch_size = points_input.shape[0]
            num_masks = 3 if self.multimask_output else 1

            # Process each mask
            for i in range(batch_size):
                for j in range(num_masks):
                    # Filter by predicted IoU if needed
                    if iou_preds[i, j] < self.pred_iou_thresh:
                        continue

                    # Get the mask logits
                    mask_logits = masks[i, j]
                    full_res_logits = torch.tensor(
                        mask_logits, device=self.predictor.device
                    )  # Convert to tensor

                    # Convert to binary if requested
                    if self.return_format == "binary_masks":
                        full_res_mask = full_res_logits > self.mask_threshold
                        all_masks.append(full_res_mask)
                    else:
                        all_masks.append(full_res_logits)

                    # Store IoU prediction and point
                    all_iou_preds.append(iou_preds[i, j].item())
                    all_points.append(points_tensor[i])

        # Stack results
        if all_masks:
            masks_tensor = torch.stack(all_masks)
            iou_preds_tensor = torch.tensor(all_iou_preds, device=self.predictor.device)
            points_tensor = torch.stack(all_points)
        else:
            # Handle case with no valid masks
            masks_tensor = torch.zeros((0, h, w), device=self.predictor.device)
            iou_preds_tensor = torch.zeros(0, device=self.predictor.device)
            points_tensor = torch.zeros((0, 2), device=self.predictor.device)

        # Clean up
        self.predictor.reset_predictor()

        # Return results
        return {
            "masks": masks_tensor.cpu(),  # Shape: (N, H, W)
            "iou_preds": iou_preds_tensor.cpu(),
            "points": points_tensor.cpu(),
        }
