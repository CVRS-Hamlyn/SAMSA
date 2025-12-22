"""
Models should expect
:param: reference_spectrum (np.ndarray): Reference spectrum (dim,)
:param: spectra (np.ndarray): Comparison spectra (N, dim)
:return: np.ndarray: Similarity (N,)
"""

import math
import os
import sys
from abc import ABC

import numpy as np
import PIL
import PIL.Image
import torch
import torch.nn.functional as F
from torch import nn, optim

import wandb
from datasets import BaseDataset

from sam2.sam2_image_predictor import SAM2ImagePredictor


class BaseModel(nn.Module, ABC):
    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list):
        """
        hsi: (C x H x W) spectra
        rgb: (H x W x C) RGB Image
        points: [(i, j)] list of points of positive spectra

        return: (H x W) Similarity (similarity)
        """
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

    return tensor.max().item()  # Global max as a float


def nanmin(tensor, infill_value: float = 0):
    nan_mask = torch.isnan(tensor)

    if nan_mask.all():
        return infill_value

    tensor = torch.where(
        nan_mask, torch.tensor(float("inf"), device=tensor.device), tensor
    )

    return tensor.min().item()  # Global min as a float


def pearson_correlation_torch(reference_spectra, spectra):
    """
    Compute Pearson correlation coefficient using PyTorch.

    Args:
        reference_spectra (torch.Tensor): Reference spectra (C, dim)
        spectra (torch.Tensor): Comparison spectra (N, dim)

    Returns:
        torch.Tensor: Correlation coefficients (C, N)
    """
    # Center the data by subtracting means
    ref_mean = torch.mean(reference_spectra, dim=1, keepdim=True)
    ref_centered = reference_spectra - ref_mean

    spectra_mean = torch.mean(spectra, dim=1, keepdim=True)
    spectra_centered = spectra - spectra_mean

    # Calculate numerator using matrix multiplication
    numerator = torch.mm(ref_centered, spectra_centered.t())

    # Calculate denominators
    ref_std = torch.sqrt(torch.sum(ref_centered**2, dim=1))
    spectra_std = torch.sqrt(torch.sum(spectra_centered**2, dim=1))

    # Compute correlation coefficients with broadcasting
    denominator = torch.outer(ref_std, spectra_std)
    r_values = numerator / denominator

    # Handle numerical instabilities
    r_values = torch.clamp(r_values, -1.0, 1.0)

    return r_values


def spectral_angle_torch(reference_spectra, spectra):
    """
    Compute mean spectral angle using PyTorch.

    Args:
        reference_spectra (torch.Tensor): Reference spectra (C, dim)
        spectra (torch.Tensor): Comparison spectra (N, dim)

    Returns:
        torch.Tensor: Mean spectral angles (N,)
    """
    # Normalize vectors
    ref_norm = reference_spectra / torch.norm(reference_spectra, dim=1)[:, None]
    spectra_norm = spectra / torch.norm(spectra, dim=1)[:, None]

    # Compute dot product for all pairs (C, N)
    dot_products = torch.mm(ref_norm, spectra_norm.t())

    # Compute arccos and mean across reference spectra
    angles = torch.arccos(torch.clamp(dot_products, -1, 1))
    return angles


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


class ThresholdSAM(BaseModel):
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
        out = out.reshape(H, W)
        return (out > 0.98).float()


class CosineSim(BaseModel):
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = spectral_angle_torch
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward(self, hsi: torch.tensor, rgb: None, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()

        # normalize reference spectra
        ref_spectra = ref_spectra / torch.norm(ref_spectra, dim=1, keepdim=True)

        # normalize all image spectra
        x2 = x2 / torch.norm(x2, dim=1, keepdim=True)

        # compute cosine similarity (dot product of normalized vectors)
        out = torch.mm(ref_spectra, x2.t())

        # replace NaN values with minimum non-NaN similarity
        min_val = nanmin(out, infill_value=-1)
        out = torch.nan_to_num(out, nan=min_val)

        if out.shape[0] > 1:
            out = torch.max(out, dim=0)[0]
        return out.reshape(H, W)


class PCC(BaseModel):
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = pearson_correlation_torch
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward(self, hsi: torch.tensor, rgb: None, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        out = (out + 1) / 2
        min_val = nanmin(out, infill_value=0)
        out = torch.nan_to_num(out, nan=min_val)
        # Normalize the correlation to range [0, 1]
        out = self.reduction(out)
        return out.reshape(H, W)


def equalize_histogram(
    x: torch.Tensor, num_bins: int = 256, value_range: tuple = (0, math.pi)
) -> torch.Tensor:
    """
    Perform histogram equalization on input tensor.

    Args:
        x: Input tensor to equalize (can be on CPU or CUDA)
        num_bins: Number of bins for histogram
        value_range: Tuple of (min, max) values for binning

    Returns:
        Equalized tensor with same shape as input
    """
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


class EqualizedPCC(BaseModel):
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = pearson_correlation_torch
        self.reduction = lambda x: torch.max(x, dim=0)[0]
        self.equalize = equalize_histogram

    def forward(self, hsi: torch.tensor, rgb: None, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H * W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        # Normalize the correlation to range [0, 1]
        out = (out + 1) / 2
        min_val = nanmin(out, infill_value=0)
        out = torch.nan_to_num(out, nan=min_val)
        out = self.equalize(out, value_range=(0, 1))  # apply equalization
        out = self.reduction(out)
        return out.reshape(H, W)


class Sam2_tiny(BaseModel):
    def __init__(self, hf_str: str = "facebook/sam2.1-hiera-tiny"):
        super().__init__()
        self.sam_2 = SAM2ImagePredictor.from_pretrained(hf_str)

    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        """
        hsi: (C x H x W) spectra
        rgb: (H x W x C) RGB Image
        points: [(j, i)] list of points of positive spectra
        return: (H x W) Similarity
        """
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            self.sam_2.set_image(rgb)
            mask_logits, scores, _ = self.sam_2.predict(
                point_coords=[(x, y) for y, x in points],
                point_labels=np.array([1] * len(points)),
                multimask_output=True,
                return_logits=True,
            )
            sorted_ind = np.argsort(scores)[::-1]
        return torch.tensor(mask_logits[sorted_ind][0], device=hsi.device)  # sigmoid

    def convert_to_sim(self, x):
        return torch.sigmoid(x)


class Sam2_small(Sam2_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-small"
        super().__init__(hf_str=hf_str)


class Sam2_base(Sam2_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-base-plus"
        super().__init__(hf_str=hf_str)


class Sam2_large(Sam2_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-large"
        super().__init__(hf_str=hf_str)


class Sam2SAMIntersection(BaseModel):
    def __init__(self):
        super().__init__()
        # Create a new instance of the predictor
        self.predictor = SAM2ImagePredictor.from_pretrained(
            "facebook/sam2.1-hiera-large"
        )

        self.compute_angles = spectral_angle_torch
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]

    def forward_sam(self, rgb: PIL.Image, points: list[tuple[int, int]]):
        """
        hsi: (C x H x W) spectra
        rgb: (H x W x C) RGB Image
        points: [(j, i)] list of points of positive spectra
        return: (H x W) Similarity
        """
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            self.predictor.set_image(rgb)
            mask_logits, scores, _ = self.predictor.predict(
                point_coords=[(x, y) for y, x in points],
                point_labels=np.array([1] * len(points)),
                multimask_output=True,
                return_logits=True,
            )
            sorted_ind = np.argsort(scores)[::-1]
        return torch.tensor(mask_logits[sorted_ind][0])  # sigmoid

    def forward_angles(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # hsi = hsi[:4, :, :]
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
        # first thing is we forward pass SAM2
        logits = self.forward_sam(rgb, points)
        sim = torch.sigmoid(logits).to(hsi.device)
        # now we forward spectral angles
        angles = self.forward_angles(hsi, points)
        # equalize
        # now we just combine them (intersection)
        out = sim * angles
        return out

    def convert_to_sim(self, x):
        return x


"""
We finetune SAM2 here...
"""

class FinetuneSam2_tiny(BaseModel):
    def __init__(self, hf_str: str = "facebook/sam2.1-hiera-tiny"):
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
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)  # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask

    def convert_to_sim(self, x):
        return torch.sigmoid(x)

    def get_optim_scheduler(self, dataset: BaseDataset, epochs: int):
        self.learning_rate_decoder = 0.0001
        optimizer = optim.Adam(
            [
                {
                    "params": self.sam_2.model.sam_mask_decoder.parameters(),
                    "lr": self.learning_rate_decoder,
                    "initial_lr": self.learning_rate_decoder,
                },
            ]
        )
        # Match max_lr length to optimizer param_groups
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[self.learning_rate_decoder],
            steps_per_epoch=len(dataset),
            epochs=epochs,
            pct_start=0.3,  # Optional: controls warm-up percentage
            anneal_strategy="cos",  # Optional: cosine annealing for smoother decay
            div_factor=25.0,
        )
        return optimizer, scheduler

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


class FinetuneSam2_small(FinetuneSam2_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-small"
        super().__init__(hf_str=hf_str)


class FinetuneSam2_base(FinetuneSam2_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-base-plus"
        super().__init__(hf_str=hf_str)


class FinetuneSam2_large(FinetuneSam2_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-large"
        super().__init__(hf_str=hf_str)


class FinetuneSam2_tiny_mask(FinetuneSam2_tiny):
    def __init__(self, hf_str: str = "facebook/sam2.1-hiera-tiny"):
        super().__init__()
        # Create a new instance of the predictor
        self.sam_2 = SAM2ImagePredictor.from_pretrained(hf_str)

        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Freeze SAM2 Components
        for param in self.sam_2.model.image_encoder.parameters():
            param.requires_grad = False
        
        # Make mask encoder trainable
        for param in self.sam_2.model.sam_prompt_encoder.parameters():
            param.requires_grad = True

        # Make mask_decoder trainable
        for param in self.sam_2.model.sam_mask_decoder.parameters():
            param.requires_grad = True

class FinetuneSam2_tiny_hires(FinetuneSam2_tiny):
    """
    This model combines high res features with Equalized SAM,
    During deconvolution, perhaps the model can learn to use SAM.
    """

    def __init__(self, hf_str="facebook/sam2.1-hiera-tiny"):
        super().__init__(hf_str=hf_str)
        # compute angles
        self.compute_angles = spectral_angle_torch
        # self.equalize = torch.compile(equalize_histogram)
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


class FinetuneSam2_small_hires(FinetuneSam2_tiny_hires):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-small"
        super().__init__(hf_str=hf_str)


class FinetuneSam2_base_hires(FinetuneSam2_tiny_hires):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-base-plus"
        super().__init__(hf_str=hf_str)


class FinetuneSam2_large_hires(FinetuneSam2_tiny_hires):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-large"
        super().__init__(hf_str=hf_str)


class FinetuneSAM2NoTumour(FinetuneSam2_large):
    def __init__(self):
        super().__init__()


class FinetuneSAM2HiResNoTumour(FinetuneSam2_large_hires):
    def __init__(self):
        super().__init__()


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class SimilarityUNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Initial number of channels is 2 (one for each similarity map)
        self.inc = DoubleConv(2, 64)

        # Encoder (downsampling)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))

        # Decoder (upsampling)
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(256, 128)  # 256 because of skip connection

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(128, 64)  # 128 because of skip connection

        # Final layer to output single channel similarity map
        self.outc = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x1, x2):
        # Ensure inputs are properly shaped (B, C, H, W)
        if len(x1.shape) == 2:  # If input is (H, W)
            x1 = x1.unsqueeze(0)  # Add batch dimension: (1, H, W)
        if len(x2.shape) == 2:
            x2 = x2.unsqueeze(0)

        # Add channel dimension if not present
        if len(x1.shape) == 3:  # If input is (B, H, W)
            x1 = x1.unsqueeze(1)  # Add channel dimension: (B, 1, H, W)
        if len(x2.shape) == 3:
            x2 = x2.unsqueeze(1)

        # Combine the two similarity maps into a single input tensor
        x = torch.cat([x1, x2], dim=1)  # Results in (B, 2, H, W)

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        # Decoder with skip connections
        x = self.up1(x3)
        x = torch.cat([x, x2], dim=1)
        x = self.up_conv1(x)

        x = self.up2(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_conv2(x)

        # Final output
        x = self.outc(x)

        return x


class Sam2_large_SAMUNet(BaseModel):
    def __init__(self):
        super().__init__()
        # sam prediction
        self.sam_model = EqualizedSAM()
        self.sam_2 = Sam2_large()
        # combination model
        self.comb_model = SimilarityUNet()

    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list):
        # run each modality individually
        sam_map = self.sam_model(hsi, rgb, points)  # (H, W)
        sam2_logits = self.sam_2(hsi, rgb, points)  # (H, W)

        # Store original size
        original_size = sam_map.shape

        # Resize both maps to 256x256
        sam_map_resized = F.interpolate(
            sam_map.unsqueeze(0).unsqueeze(0),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )
        sam2_logits_resized = F.interpolate(
            sam2_logits.unsqueeze(0).unsqueeze(0),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )

        # Combine using U-Net
        combined = self.comb_model(sam2_logits_resized, sam_map_resized)

        # Resize back to original size
        output = F.interpolate(
            combined.unsqueeze(1) if len(combined.shape) == 2 else combined,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )

        return output.squeeze(0).squeeze(0)  # Back to (H, W)

    def convert_to_sim(self, x):
        return torch.sigmoid(x)

    def get_optim_scheduler(self, dataset: BaseDataset, epochs: int):
        """
        Get optimizer and learning rate scheduler suited for CNN architecture.
        Uses a more standard learning rate schedule without extensive warmup.
        """
        self.learning_rate = 1e-3  # Higher initial learning rate for CNN
        optimizer = torch.optim.Adam(
            [
                {"params": self.parameters(), "lr": self.learning_rate},
            ]
        )

        # MultiStepLR with standard milestone-based decay
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                epochs // 2,
                epochs * 3 // 4,
            ],  # Decay at 50% and 75% of training
            gamma=0.1,  # Decay factor
        )
        return optimizer, scheduler

    def save_model(self, val_loss, fold_num, dataset_name, logger, dir="tmp"):
        """Saves the mask decoder weights and other metadata."""

        os.makedirs(dir, exist_ok=True)
        model_name = f"{self.__class__.__name__}-fold_{fold_num}-{dataset_name}.pt"
        save_path = os.path.join(dir, model_name)

        checkpoint = {
            "combined_model_state_dict": self.comb_model.state_dict(),
            "val_loss": val_loss,
            "dataset_name": dataset_name,
            # Any other metadata
        }
        torch.save(checkpoint, save_path)

        print(f"Model saved locally at: {save_path}")

        if logger:
            artifact_name = f"{self.__class__.__name__}-fold_{fold_num}"
            artifact = wandb.Artifact(
                name=artifact_name,
                type="model",
                description=f"Model checkpoint with validation loss: {val_loss:.4f}",
            )

            artifact.add_file(save_path)

            wandb.log({"saved_model_path": save_path, "artifact_name": artifact_name})
            wandb.run.log_artifact(artifact)
            print(f"Model saved to WandB as artifact: {artifact_name}")

        os.remove(save_path)  # remove for now, checking if file problem

        return save_path


class SAMSAPrompted_tiny(FinetuneSam2_tiny):
    """
    Prompts with spectral angles instead.
    """

    def __init__(self, hf_str="facebook/sam2.1-hiera-tiny"):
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


class SAMSAPrompted_small(SAMSAPrompted_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-small"
        super().__init__(hf_str=hf_str)


class SAMSAPrompted_base(SAMSAPrompted_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-base-plus"
        super().__init__(hf_str=hf_str)


class SAMSAPrompted_large(SAMSAPrompted_tiny):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-large"
        super().__init__(hf_str=hf_str)


"""Mask Encoder trainable"""
class SAMSAPrompted_tiny_mask(FinetuneSam2_tiny_mask):
    """
    Prompts with spectral angles instead.
    """

    def __init__(self, hf_str="facebook/sam2.1-hiera-tiny"):
        super().__init__(hf_str=hf_str)
        # compute angles
        self.compute_angles = spectral_angle_torch
        # self.equalize = torch.compile(equalize_histogram)
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]


class SAMSAPrompted_large_mask(SAMSAPrompted_tiny_mask):
    def __init__(self):
        hf_str = "facebook/sam2.1-hiera-large"
        super().__init__(hf_str=hf_str)


"""
These models we added for the Journal
"""
from med_sam_adapter import build  # noqa: E402


class MedSamAdapter(BaseModel):
    """
    all from https://github.com/SuperMedIntel/Medical-SAM-Adapter/ :
    So for medsam we need two weights
    sam_vit_b and the surigcal instrument one
    base:
    wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
    surgical instrument:
    wget https://huggingface.co/KidsWithTokens/Medical-Adapter-Zoo/resolve/main/Surgical_Instrument_Video_SAM_1024.pth

    put them wherever but change the args
    """

    def __init__(self):
        super().__init__()
        # first thing we do is load sam adapter
        args = build.parse_args()
        args.sam_ckpt = "med_sam_adapter/checkpoint/sam_vit_b_01ec64.pth"
        # args.updated_weights_ckpt = "med_sam_adapter/checkpoint/Surgical_Instrument_Video_SAM_1024.pth"
        self.net = build.get_medsamadapter(args)
        with open(args.sam_ckpt, "rb") as f:
            state_dict = torch.load(f)
            new_state_dict = {
                k: v
                for k, v in state_dict.items()
                if k in self.net.state_dict()
                and self.net.state_dict()[k].shape == v.shape
            }
            self.net.load_state_dict(new_state_dict, strict=False)

        # load task-specific adapter
        # adapter_path = args.updated_weights_ckpt
        # checkpoint_file = os.path.join(adapter_path)
        # assert os.path.exists(checkpoint_file)
        # loc = 'cuda:{}'.format(args.gpu_device)
        # checkpoint = torch.load(checkpoint_file, map_location=loc)
        # state_dict = checkpoint['state_dict']
        # new_state_dict = state_dict
        # net.load_state_dict(new_state_dict,strict = False)
        # freeze everything but adapter for training
        for n, value in self.net.image_encoder.named_parameters():
            if "Adapter" not in n:
                value.requires_grad = False
            else:
                value.requires_grad = True
        self.resize_size = args.image_size
        trainable_params = sum(
            p.numel() for p in self.net.parameters() if p.requires_grad
        )
        print(f"Trainable parameters: {trainable_params:,}")

    def forward(self, hsi: torch.Tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            # okay we have a 0-255 tensor so we must convert to float
            img = torch.from_numpy(np.asarray(rgb)).permute(2, 0, 1).unsqueeze(0)
            _, _, orig_h, orig_w = img.size()

            # pre-process img
            # Resize image tensor to (self.resize_size, self.resize_size)
            img = F.interpolate(
                img,
                size=(self.resize_size, self.resize_size),
                mode="bilinear",
                align_corners=False,
            )
            img = img.to(self.net.device)
            img = self.net.preprocess(img)  # [1, C, H, W]

            # Convert (i, j) → (x, y)
            point_coords = torch.tensor(
                [[x, y] for y, x in points], dtype=torch.float32, device=self.net.device
            )  # [N, 2]
            point_labels = torch.ones(
                len(point_coords), dtype=torch.float32, device=self.net.device
            )  # [N]

            # Scale point coordinates to match resized image
            scale_x = self.resize_size / orig_w
            scale_y = self.resize_size / orig_h
            point_coords[:, 0] *= scale_x  # scale x
            point_coords[:, 1] *= scale_y  # scale y

            # convert to pt
            point_coords = point_coords.unsqueeze(0)  # [1, N, 2]
            point_labels = point_labels.unsqueeze(0)  # [1, N]
            # pt
            pt = (point_coords, point_labels)
            image_embeddings = self.net.image_encoder(img)
            sparse_embeddings, dense_embeddings = self.net.prompt_encoder(
                points=pt,
                boxes=None,
                masks=None,
            )
            # Decode masks
            low_res_masks, iou_predictions = self.net.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.net.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
            )

            # Resize to original image resolution
            pred = F.interpolate(
                low_res_masks,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            # Pick best prediction
            best_idx = torch.argmax(iou_predictions, dim=0).item()
            pred = pred[0, best_idx]  # [H, W]

        return pred

    def convert_to_sim(self, x):
        return torch.sigmoid(x)

    def get_optim_scheduler(self, dataset: BaseDataset, epochs: int):
        optimizer = optim.Adam(
            self.net.parameters(),
            lr=1e-4,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=0,
            amsgrad=False,
        )
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.5
        )  # learning rate decay
        return optimizer, scheduler

    def save_model(self, val_loss, fold_num, dataset_name, logger, dir="tmp"):
        """Saves the mask decoder weights and other metadata."""

        os.makedirs(dir, exist_ok=True)
        model_name = f"{self.__class__.__name__}-fold_{fold_num}-{dataset_name}.pt"
        save_path = os.path.join(dir, model_name)

        checkpoint = {
            "combined_model_state_dict": self.net.state_dict(),
            "val_loss": val_loss,
            "dataset_name": dataset_name,
            # Any other metadata
        }
        torch.save(checkpoint, save_path)

        print(f"Model saved locally at: {save_path}")

        if logger:
            artifact_name = f"{self.__class__.__name__}-fold_{fold_num}"
            artifact = wandb.Artifact(
                name=artifact_name,
                type="model",
                description=f"Model checkpoint with validation loss: {val_loss:.4f}",
            )

            artifact.add_file(save_path)

            wandb.log({"saved_model_path": save_path, "artifact_name": artifact_name})
            wandb.run.log_artifact(artifact)
            print(f"Model saved to WandB as artifact: {artifact_name}")

        os.remove(save_path)  # remove for now, checking if file problem
        return save_path
