"""
models.py includes the models used for interactive segmentation.
"""


from abc import ABC
import os
import PIL
import math
import numpy as np

import torch
from torch import nn
import torch.nn.functional as F

# SAM2
from sam2.sam2_image_predictor import SAM2ImagePredictor


class BaseModel(nn.Module, ABC):
    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list):
        raise NotImplementedError()

    def convert_to_sim(self, x):
        return x


def nanmax(tensor, infill_value: float = math.pi):
    nan_mask = torch.isnan(tensor)

    if nan_mask.all():
        return infill_value

    tensor = torch.where(
        nan_mask, torch.tensor(float("-inf"), device=tensor.device), tensor
    )

    return tensor.max().item() 


def nanmin(tensor, infill_value: float = 0):
    nan_mask = torch.isnan(tensor)

    if nan_mask.all():
        return infill_value

    tensor = torch.where(
        nan_mask, torch.tensor(float("inf"), device=tensor.device), tensor
    )

    return tensor.min().item()


def spectral_angle_torch(reference_spectra, spectra):
    # Normalize vectors
    ref_norm = reference_spectra / torch.norm(reference_spectra, dim=1)[:, None]
    spectra_norm = spectra / torch.norm(spectra, dim=1)[:, None]

    # Compute dot product for all pairs (C, N)
    dot_products = torch.mm(ref_norm, spectra_norm.t())

    # Compute arccos and mean across reference spectra
    angles = torch.arccos(torch.clamp(dot_products, -1, 1))
    return angles


def equalize_histogram(
    x: torch.Tensor, num_bins: int = 256, value_range: tuple = (0, math.pi)
) -> torch.Tensor:
    min_val, max_val = value_range
    # histc requires input to be float
    hist = torch.histc(x.float(), bins=num_bins, min=min_val, max=max_val)
    cdf = torch.cumsum(hist, dim=0)
    cdf = cdf / cdf[-1]  # normalize to [0, 1]

    # map values to equalized histogram using interpolation
    bin_width = (max_val - min_val) / num_bins
    bin_indices = ((x - min_val) / bin_width).long().clamp(0, num_bins - 1)

    # index the cdf with the bin indices
    x_eq = cdf[bin_indices] * (max_val - min_val) + min_val

    return x_eq


class SAM(BaseModel):
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = spectral_angle_torch
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward(self, hsi: torch.tensor, rgb: None, points: list[tuple[int, int]]):
        # hsi = hsi[:4, :, :]
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        max_val = nanmax(out, infill_value=math.pi)
        out = torch.nan_to_num(out, nan=max_val)
        out = 1 - (out / math.pi)
        out = self.reduction(out)
        return out.reshape(H, W)


class EqualizedSAM(BaseModel):
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = spectral_angle_torch
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward(self, hsi: torch.tensor, rgb: None, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()

        # compute output
        out = self.compute_angles(ref_spectra, x2)
        max_val = nanmax(out, infill_value=math.pi)
        out = torch.nan_to_num(out, nan=max_val)
        out = self.equalize(out)  # apply equalization
        out = 1 - (out / math.pi)
        out = self.reduction(out)
        return out.reshape(H, W)
 

class SAM2(BaseModel):
    def __init__(self, hf_str: str = "facebook/sam2.1-hiera-large"):
        super().__init__()
        # Create a new instance of the predictor
        self.sam_2 = SAM2ImagePredictor.from_pretrained(hf_str)

        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Freeze SAM2 Components
        for param in self.sam_2.model.image_encoder.parameters():
            param.requires_grad = False
        for param in self.sam_2.model.sam_prompt_encoder.parameters():
            param.requires_grad = False

        # Make mask_decoder trainable
        for param in self.sam_2.model.sam_mask_decoder.parameters():
            param.requires_grad = True

    def forward_sam2_embedding(self, rgb: PIL.Image):
        self.sam_2.set_image(rgb)
        return self.sam_2.get_image_embedding()

    def forward_sam2_prompt(self, points: list[tuple[int, int]]):
        point_coords = [(x, y) for y, x in points]
        point_labels = np.array([1] * len(points))
        box = None
        mask_input = None
        normalize_coords = True

        mask_input, unnorm_coords, labels, unnorm_box = self.sam_2._prep_prompts(
            point_coords, point_labels, box, mask_input, normalize_coords
        )

        concat_points = (unnorm_coords, labels)
        sparse_embeddings, dense_embeddings = self.sam_2.model.sam_prompt_encoder(
            points=concat_points,
            boxes=unnorm_box,
            masks=mask_input,
        )
        return sparse_embeddings, dense_embeddings

    def get_feat_s0(self):
        if self.store_feat_s0 is not None:
            return self.store_feat_s0.detach().cpu()
        else:
            return None

    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
            sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(points)

            high_res_features = [
                feat_level[-1].unsqueeze(0)
                for feat_level in self.sam_2._features["high_res_feats"]
            ]
            self.store_feat_s0 = high_res_features[0]
            low_res_masks, iou_predictions, _, _ = self.sam_2.model.sam_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.sam_2.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=high_res_features,
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            iou_predictions = iou_predictions.squeeze(0)
            masks = masks.squeeze(0)

            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]
            return mask

    def convert_to_sim(self, x):
        return torch.sigmoid(x)

    def load_model_from_path(self, path, map_location=None):
        """Loads only the mask decoder weights from a checkpoint."""
        try:
            # Set weights_only=False if your checkpoint contains non-tensor objects
            # that you need to load. It's safer if you trust the source.
            checkpoint = torch.load(path, map_location=map_location)
            
            self.sam_2.model.sam_mask_decoder.load_state_dict(
                checkpoint["mask_decoder_state_dict"]
            )
            print(f"✅ Mask decoder weights loaded successfully from: {path}")

        except FileNotFoundError:
            print(f"❌ Error: Checkpoint file not found at: {path}")
            return
        except KeyError:
            print(
                "❌ Error: 'mask_decoder_state_dict' not found in checkpoint. Are you loading the correct file?"
            )
            return
        except RuntimeError as e:
            print(f"❌ Error loading state_dict: {e}. Ensure model architectures match.")
            return
        except Exception as e:
            print(f"❌ An unexpected error occurred during loading: {e}")
            return
        
        self.eval() # Set the model to evaluation mode after loading

    def save_model(self, save_path: str, val_loss: float, dataset_name: str):
        """Saves the mask decoder weights and metadata to a specified path."""
    
        # Automatically create the directory from the path if it doesn't exist
        save_dir = os.path.dirname(save_path)
        if save_dir:  # Handles cases where path is just a filename in the current dir
            os.makedirs(save_dir, exist_ok=True)

        checkpoint = {
            "mask_decoder_state_dict": self.sam_2.model.sam_mask_decoder.state_dict(),
            "val_loss": val_loss,
            "dataset_name": dataset_name,
        }
    
        torch.save(checkpoint, save_path)
        print(f"✅ Model saved locally at: {save_path}")
        return save_path

class SAMSA(SAM2):
    def __init__(self, hf_str="facebook/sam2.1-hiera-large"):
        super().__init__(hf_str=hf_str)
        # compute angles
        self.compute_angles = spectral_angle_torch
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward_sam(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        max_val = nanmax(out, infill_value=math.pi)
        out = torch.nan_to_num(out, nan=max_val)
        out = self.equalize(out)  # apply equalization
        out = 1 - (out / math.pi)
        out = self.reduction(out)
        return out.reshape(H, W)

    def combine_hi_res(
        self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor
    ):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0)
        sam_map_256 = F.interpolate(
            sam_map_expanded, size=(256, 256), mode="bilinear", align_corners=False
        )
        feat_s0 = feat_s0 * sam_map_256
        return feat_s0, feat_s1

    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
            sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(points)

            # calculate sam_map
            sam_map = self.forward_sam(hsi, points)

            high_res_features = [
                feat_level[-1].unsqueeze(0)
                for feat_level in self.sam_2._features["high_res_feats"]
            ]  # [torch.Size([1, 32, 256, 256]), torch.Size([1, 64, 128, 128])]

            feat_s0, feat_s1 = high_res_features

            feat_s0, feat_s1 = self.combine_hi_res(feat_s0, feat_s1, sam_map)
            self.store_feat_s0 = feat_s0

            low_res_masks, iou_predictions, _, _ = self.sam_2.model.sam_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.sam_2.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=[feat_s0, feat_s1],
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)  # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask


class SAMSA2(SAM2):
    def __init__(self, hf_str="facebook/sam2.1-hiera-large"):
        super().__init__(hf_str=hf_str)
        # compute angles
        self.compute_angles = spectral_angle_torch
        # self.equalize = torch.compile(equalize_histogram)
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward_sam2_prompt(self, points: list[tuple[int, int]], mask: torch.tensor):
        point_coords = [(x, y) for y, x in points]
        point_labels = np.array([1] * len(points))
        box = None
        mask_input = mask
        normalize_coords = True

        mask_input, unnorm_coords, labels, unnorm_box = self.sam_2._prep_prompts(
            point_coords, point_labels, box, mask_input, normalize_coords
        )

        concat_points = (unnorm_coords, labels)
        sparse_embeddings, dense_embeddings = self.sam_2.model.sam_prompt_encoder(
            points=concat_points,
            boxes=unnorm_box,
            masks=mask_input,
        )
        return sparse_embeddings, dense_embeddings

    def forward_angles(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        max_val = nanmax(out, infill_value=math.pi)
        out = torch.nan_to_num(out, nan=max_val)
        out = self.equalize(out)  # apply equalization
        out = 1 - (out / math.pi)
        out = self.reduction(out)
        return out.reshape(H, W)

    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            # 1. calc image embeddings
            image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
            # 2. calc spectral angles: float 0-1 (H, W)
            sam_map = self.forward_angles(hsi, points)
            # 3. resize to 256
            sam_map = F.interpolate(
                sam_map.unsqueeze(0).unsqueeze(0),
                size=(256, 256),
                mode="bilinear",
                align_corners=False,
            )
            # 3. prompt sam with points and angles
            sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(
                points, sam_map
            )
            # 4. normal sam
            high_res_features = [
                feat_level[-1].unsqueeze(0)
                for feat_level in self.sam_2._features["high_res_feats"]
            ]
            self.store_feat_s0 = high_res_features[0]
            low_res_masks, iou_predictions, _, _ = self.sam_2.model.sam_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.sam_2.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=high_res_features,
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)  # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask