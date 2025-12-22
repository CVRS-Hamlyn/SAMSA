"""
Models should expect
:param: reference_spectrum (np.ndarray): Reference spectrum (dim,)
:param: spectra (np.ndarray): Comparison spectra (N, dim)
:return: np.ndarray: Similarity (N,)
"""
import math
from abc import ABC
import os
import PIL.Image
import torch
from torch import nn
import numpy as np
import PIL
from spectral_angle import spectral_angle_torch, pearson_correlation_torch
from torch import optim
import torch.nn.functional as F
from datasets import BaseDataset
from timm.layers import DropPath
import wandb
import sys
sys.path.append("/home/tay/Documents/segment-anything")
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
    
    tensor = torch.where(nan_mask, torch.tensor(float('-inf'), device=tensor.device), tensor)
    
    return tensor.max().item()  # Global max as a float


def nanmin(tensor, infill_value: float = 0):
    nan_mask = torch.isnan(tensor)
    
    if nan_mask.all():
        return infill_value
    
    tensor = torch.where(nan_mask, torch.tensor(float('inf'), device=tensor.device), tensor)
    
    return tensor.min().item()  # Global min as a float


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
        x2 = hsi.reshape(C, H*W).t()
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
        x2 = hsi.reshape(C, H*W).t()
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
        x2 = hsi.reshape(C, H*W).t()
    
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
        x2 = hsi.reshape(C, H*W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        out = (out + 1) / 2
        min_val = nanmin(out, infill_value=0)
        out = torch.nan_to_num(out, nan=min_val)
        # Normalize the correlation to range [0, 1]
        out = self.reduction(out)
        return out.reshape(H, W)


def equalize_histogram(x: torch.Tensor, num_bins: int = 256, value_range: tuple = (0, math.pi)) -> torch.Tensor:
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
        x2 = hsi.reshape(C, H*W).t()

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
        x2 = hsi.reshape(C, H*W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        # Normalize the correlation to range [0, 1]
        out = (out + 1) / 2
        min_val = nanmin(out, infill_value=0)
        out = torch.nan_to_num(out, nan=min_val)
        out = self.equalize(out, value_range=(0, 1))  # apply equalization
        out = self.reduction(out)
        return out.reshape(H, W)


class Sam2(BaseModel):
    def __init__(self):
        super().__init__()
        # Create a new instance of the predictor
        self.sam_2 = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    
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
                point_labels=np.array([1]*len(points)),
                multimask_output=True,
                return_logits=True
            )
            sorted_ind = np.argsort(scores)[::-1]
        return torch.tensor(mask_logits[sorted_ind][0], device=hsi.device)  # sigmoid
    
    def convert_to_sim(self, x):
        return torch.sigmoid(x)


class Sam2SAMIntersection(BaseModel):
    def __init__(self):
        super().__init__()
        # Create a new instance of the predictor
        self.predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
        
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
                point_labels=np.array([1]*len(points)),
                multimask_output=True,
                return_logits=True
            )
            sorted_ind = np.argsort(scores)[::-1]
        return torch.tensor(mask_logits[sorted_ind][0])  # sigmoid
    
    def forward_angles(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # hsi = hsi[:4, :, :]
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H*W).t()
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
class FinetuneSAM2(BaseModel):
    def __init__(self):
        super().__init__()
        # Create a new instance of the predictor
        self.sam_2 = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")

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
    
    def forward(self, _: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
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
                high_res_features=high_res_features
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask

    def convert_to_sim(self, x):
        return torch.sigmoid(x)

    def get_optim_scheduler(self, dataset: BaseDataset, epochs: int):
        self.learning_rate_decoder = 0.0001
        optimizer = optim.Adam([
                {"params": self.sam_2.model.sam_mask_decoder.parameters(), "lr": self.learning_rate_decoder, "initial_lr": self.learning_rate_decoder},
            ])
        # Match max_lr length to optimizer param_groups
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[self.learning_rate_decoder],
            steps_per_epoch=len(dataset),
            epochs=epochs,
            pct_start=0.3,              # Optional: controls warm-up percentage
            anneal_strategy='cos',      # Optional: cosine annealing for smoother decay
            div_factor=25.0
        )
        return optimizer, scheduler

    def load_model_from_path(self, path, map_location=None):
        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=True)
            self.sam_2.model.sam_mask_decoder.load_state_dict(checkpoint['mask_decoder_state_dict'])
            print(f"Mask decoder weights loaded from: {path}")

        except FileNotFoundError:
            print(f"Error: Checkpoint file not found at: {path}")
            return  # Or raise the exception if you want to stop execution

        except KeyError:
            print("Error: 'mask_decoder_state_dict' not found in checkpoint.  Are you loading the correct file?")
            return

        except RuntimeError as e: # Catch potential mismatch errors
            print(f"Error loading state_dict: {e}. Ensure model architectures match.")
            return

        except Exception as e:  # Catch other potential loading errors
            print(f"An unexpected error occurred during loading: {e}")
            return
        self.eval()
    
    def save_model(self, val_loss, fold_num, dataset_name, logger, dir="tmp"):
        """Saves the mask decoder weights and other metadata."""

        os.makedirs(dir, exist_ok=True)
        model_name = f"{self.__class__.__name__}-fold_{fold_num}-{dataset_name}.pt"
        save_path = os.path.join(dir, model_name)

        checkpoint = {
            'mask_decoder_state_dict': self.sam_2.model.sam_mask_decoder.state_dict(),
            'val_loss': val_loss,
            'dataset_name': dataset_name,
            # Any other metadata
        }
        torch.save(checkpoint, save_path)

        print(f"Model saved locally at: {save_path}")

        if logger:
            artifact_name = f"{self.__class__.__name__}-fold_{fold_num}"
            artifact = wandb.Artifact(
                name=artifact_name,
                type='model',
                description=f'Model checkpoint with validation loss: {val_loss:.4f}'
            )

            artifact.add_file(save_path)

            wandb.log({
                'saved_model_path': save_path,
                'artifact_name': artifact_name
            })
            wandb.run.log_artifact(artifact)
            print(f"Model saved to WandB as artifact: {artifact_name}")

        return save_path

        

class FinetuneSAM2HiRes(FinetuneSAM2):
    """
    This model combines high res features with Equalized SAM,
    During deconvolution, perhaps the model can learn to use SAM. 
    """
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = spectral_angle_torch
        # self.equalize = torch.compile(equalize_histogram)
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]
    
    def forward_sam(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H*W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        max_val = nanmax(out, infill_value=math.pi)
        out = torch.nan_to_num(out, nan=max_val)
        out = self.equalize(out)  # apply equalization
        out = 1 - (out / math.pi)
        out = self.reduction(out)
        return out.reshape(H, W)
    
    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        sam_map_256 = F.interpolate(sam_map_expanded, size=(256, 256), mode='bilinear', align_corners=False)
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
            ] #[torch.Size([1, 32, 256, 256]), torch.Size([1, 64, 128, 128])]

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
                high_res_features=[feat_s0, feat_s1]
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask


class FinetuneSAM2NoTumour(FinetuneSAM2):
    def __init__(self):
        super().__init__()


class FinetuneSAM2HiResNoTumour(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()


class FinetuneSAM2HiResPCC(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = pearson_correlation_torch
        # self.equalize = torch.compile(equalize_histogram)
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]
    
    def forward_sam(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H*W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        out = (out + 1) / 2
        min_val = nanmin(out, infill_value=0)
        out = torch.nan_to_num(out, nan=min_val)
        out = self.equalize(out, (0, 1))  # apply equalization
        # Normalize the correlation to range [0, 1]
        out = self.reduction(out)
        return out.reshape(H, W)



class PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_channels=1, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        x = self.proj(x)  # Shape: (batch_size, embed_dim, H//patch_size, W//patch_size)
        x = x.flatten(2)  # Shape: (batch_size, embed_dim, num_patches)
        x = x.transpose(1, 2)  # Shape: (batch_size, num_patches, embed_dim)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding
        pe = torch.zeros(1, max_len, d_model)  # Shape: (1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class FinetuneSAM2PromptEmbedding(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
        # 256 is dim of point embeddings...
        self.patch_embed = PatchEmbed(
            patch_size=16,
            in_channels=1,
            embed_dim=256
        )
        self.pos_encode = PositionalEncoding(256)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=4,
            batch_first=True
        )
    
    def forward_ca(self, sam_map: torch.tensor, sparse_embeddings: torch.tensor):
        patches = self.patch_embed(sam_map)
        patches = self.pos_encode(patches)
        attn_output, attn_weights = self.cross_attn(
            query=sparse_embeddings,  # (B, L, D)
            key=patches,  # (B, N, D)
            value=patches  # (B, N, D)
        )
        return attn_output
    
    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
            sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(points)

            # calculate sam_map
            sam_map = self.forward_sam(hsi, points)

            # combine sam_map with sparse embeddings
            sparse_embeddings = self.forward_ca(sam_map, sparse_embeddings)

            high_res_features = [
                feat_level[-1].unsqueeze(0)
                for feat_level in self.sam_2._features["high_res_feats"]
            ] #[torch.Size([1, 32, 256, 256]), torch.Size([1, 64, 128, 128])]

            low_res_masks, iou_predictions, _, _ = self.sam_2.model.sam_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.sam_2.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=high_res_features
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class SimilarityUNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Initial number of channels is 2 (one for each similarity map)
        self.inc = DoubleConv(2, 64)
        
        # Encoder (downsampling)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(64, 128)
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(128, 256)
        )
        
        # Decoder (upsampling)
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(256, 128)  # 256 because of skip connection
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(128, 64)   # 128 because of skip connection
        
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


class Sam2SAMUNet(BaseModel):
    def __init__(self):
        super().__init__()
        # sam prediction
        self.sam_model = EqualizedSAM()
        self.sam_2 = Sam2()
        # combination model
        self.comb_model = SimilarityUNet()
    
    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list):
        # run each modality individually
        sam_map = self.sam_model(hsi, rgb, points)  # (H, W)
        sam2_logits = self.sam_2(hsi, rgb, points)   # (H, W)
        
        # Store original size
        original_size = sam_map.shape
        
        # Resize both maps to 256x256
        sam_map_resized = F.interpolate(sam_map.unsqueeze(0).unsqueeze(0), 
                                      size=(256, 256), 
                                      mode='bilinear', 
                                      align_corners=False)
        sam2_logits_resized = F.interpolate(sam2_logits.unsqueeze(0).unsqueeze(0), 
                                          size=(256, 256), 
                                          mode='bilinear', 
                                          align_corners=False)
        
        # Combine using U-Net
        combined = self.comb_model(sam2_logits_resized, sam_map_resized)
        
        # Resize back to original size
        output = F.interpolate(combined.unsqueeze(1) if len(combined.shape) == 2 else combined,
                             size=original_size,
                             mode='bilinear',
                             align_corners=False)
        
        return output.squeeze(0).squeeze(0)  # Back to (H, W)
    
    def convert_to_sim(self, x):
        return torch.sigmoid(x)
    
    def get_optim_scheduler(self, dataset: BaseDataset, epochs: int):
        """
        Get optimizer and learning rate scheduler suited for CNN architecture.
        Uses a more standard learning rate schedule without extensive warmup.
        """
        self.learning_rate = 1e-3  # Higher initial learning rate for CNN
        optimizer = torch.optim.Adam([
            {"params": self.parameters(), "lr": self.learning_rate},
        ])
        
        # MultiStepLR with standard milestone-based decay
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[epochs // 2, epochs * 3 // 4],  # Decay at 50% and 75% of training
            gamma=0.1  # Decay factor
        )
        return optimizer, scheduler
    
    def save_model(self, val_loss, fold_num, dataset_name, logger, dir="tmp"):
        """Saves the mask decoder weights and other metadata."""

        os.makedirs(dir, exist_ok=True)
        model_name = f"{self.__class__.__name__}-fold_{fold_num}-{dataset_name}.pt"
        save_path = os.path.join(dir, model_name)

        checkpoint = {
            'combined_model_state_dict': self.comb_model.state_dict(),
            'val_loss': val_loss,
            'dataset_name': dataset_name
            # Any other metadata
        }
        torch.save(checkpoint, save_path)

        print(f"Model saved locally at: {save_path}")

        if logger:
            artifact_name = f"{self.__class__.__name__}-fold_{fold_num}"
            artifact = wandb.Artifact(
                name=artifact_name,
                type='model',
                description=f'Model checkpoint with validation loss: {val_loss:.4f}'
            )

            artifact.add_file(save_path)

            wandb.log({
                'saved_model_path': save_path,
                'artifact_name': artifact_name
            })
            wandb.run.log_artifact(artifact)
            print(f"Model saved to WandB as artifact: {artifact_name}")

        return save_path


class Mlp(nn.Module):
    """ Multilayer perceptron."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ModifiedFocalModulation(nn.Module):
    def __init__(self, dim, proj_drop=0., focal_level=2, focal_window=7, focal_factor=2, use_postln=False):
        super().__init__()
        self.dim = dim
        self.focal_level = focal_level
        self.focal_window = focal_window
        self.focal_factor = focal_factor
        self.use_postln = use_postln

        # Initial embedding of single-channel input to match feature dimension
        self.input_proj = nn.Sequential(
            nn.Conv2d(1, dim//2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim//2, dim, kernel_size=1)
        )
        
        # Modified to work with embedded input
        self.f = nn.Linear(dim, dim+(self.focal_level+1), bias=True)
        self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, groups=1, bias=True)

        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.focal_layers = nn.ModuleList()

        if self.use_postln:
            self.ln = nn.LayerNorm(dim)

        for k in range(self.focal_level):
            kernel_size = self.focal_factor*k + self.focal_window
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, groups=dim, 
                        padding=kernel_size//2, bias=False),
                    nn.GELU(),
                )
            )

    def forward(self, mod):
        """
        Args:
            mod: modulation features with shape of (1, 1, H, W)
        Returns:
            modulation signal with shape of (1, C, H, W)
        """
        # First embed the 1-channel input to dim channels
        mod = self.input_proj(mod)  # (1, 1, H, W) -> (1, dim, H, W)
        
        # Reshape for linear layer
        mod = mod.permute(0, 2, 3, 1).contiguous()
        
        # Process modulation signal
        mod = self.f(mod)  # Output shape: (1, H, W, 2C+focal_level+1)
        mod = mod.permute(0, 3, 1, 2).contiguous()
        
        # Split into components
        ctx, gates = torch.split(mod, (self.dim, self.focal_level+1), 1)
        
        # Process context through focal layers
        ctx_all = 0
        for l in range(self.focal_level):
            ctx_l = self.focal_layers[l](ctx)
            ctx_all = ctx_all + ctx_l * gates[:, l:l+1]
        
        # Global context
        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level:]
        
        # Generate modulation signal
        return self.h(ctx_all)
        
        # Optional post-modulation normalization
        # if self.use_postln:
        #     x_out = x_out.permute(0, 2, 3, 1).contiguous()
        #     x_out = self.ln(x_out)
        #     x_out = x_out.permute(0, 3, 1, 2).contiguous()
        
        # return x_out


class ModifiedFocalModulationBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4., drop=0., drop_path=0., 
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 focal_level=2, focal_window=9, use_layerscale=False, layerscale_value=1e-4):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.focal_window = focal_window
        self.focal_level = focal_level
        self.use_layerscale = use_layerscale

        self.norm1 = norm_layer(dim)
        self.modulation = ModifiedFocalModulation(
            dim, focal_window=self.focal_window, focal_level=self.focal_level, proj_drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.use_layerscale:
            self.gamma_1 = nn.Parameter(layerscale_value * torch.ones((dim)), requires_grad=True)
            self.gamma_2 = nn.Parameter(layerscale_value * torch.ones((dim)), requires_grad=True)
        else:
            self.gamma_1 = 1.0
            self.gamma_2 = 1.0

    def forward(self, x, mod):
        """
        Args:
            x: Input feature, tensor size (1, C, H, W)
            mod: Modulation signal, tensor size (1, 1, H, W)
        """
        # Store original input as shortcut
        shortcut = x
        
        # Get modulation signal and apply it
        mod_signal = self.modulation(mod)
        x = x * mod_signal
        
        # Add shortcut and apply MLP
        x = shortcut + self.drop_path(self.gamma_1 * x)
        
        # Apply MLP branch - reshape for MLP
        B, C, H, W = x.shape
        x_reshaped = x.permute(0, 2, 3, 1).reshape(B*H*W, C)  # Flatten spatial dims and keep channels last
        x_mlp = self.mlp(x_reshaped)
        x_mlp = x_mlp.view(B, H, W, C).permute(0, 3, 1, 2)  # Restore original shape
        
        x = x + self.drop_path(self.gamma_2 * x_mlp)
        
        return x


"""Improve high res sam finetuning"""
class FinetuneSAM2FocalHiRes(FinetuneSAM2HiRes):
    """
    This model combines high res features with Equalized SAM,
    During deconvolution, perhaps the model can learn to use SAM. 
    """
    def __init__(self):
        super().__init__()
        self.focal_block = ModifiedFocalModulationBlock(32)
    
    def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
            sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(points)

            # calculate sam_map
            sam_map = self.forward_sam(hsi, points)
            sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
            sam_map_256 = F.interpolate(sam_map_expanded, size=(256, 256), mode='bilinear', align_corners=False)

            high_res_features = [
                feat_level[-1].unsqueeze(0)
                for feat_level in self.sam_2._features["high_res_feats"]
            ] #[torch.Size([1, 32, 256, 256]), torch.Size([1, 64, 128, 128])]

            feat_s0, feat_s1 = high_res_features

            # focal net fusion
            feat_s0 = self.focal_block(feat_s0, sam_map_256)

            low_res_masks, iou_predictions, _, _ = self.sam_2.model.sam_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.sam_2.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=[feat_s0, feat_s1]
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask


"""These models combine hi res and sam_map in different ways"""

class FinetuneSAM2MultiHiRes(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
    
    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        sam_map_256 = F.interpolate(sam_map_expanded, size=(256, 256), mode='bilinear', align_corners=False)
        sam_map_128 = F.interpolate(sam_map_expanded, size=(128, 128), mode='bilinear', align_corners=False)
        feat_s0 = feat_s0 * sam_map_256
        feat_s1 = feat_s1 * sam_map_128
        return feat_s0, feat_s1


class FinetuneSAM2HiResResidual(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
    
    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        sam_map_256 = F.interpolate(sam_map_expanded, size=(256, 256), mode='bilinear', align_corners=False)
        feat_s0 = feat_s0 + (feat_s0 * sam_map_256)
        return feat_s0, feat_s1


class SAMFiLMRefinement(nn.Module):
    def __init__(self, in_channels, target_size=256):
        super().__init__()
        self.target_size = target_size
        
        self.condition_network = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, in_channels * 2, 1)
        )
        
        self.post_process = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, feat, sam_map):
        # Resize SAM map to fixed size
        sam_map_resized = F.interpolate(
            sam_map,
            size=(self.target_size, self.target_size),
            mode='bilinear',
            align_corners=False
        )
        
        modulation = self.condition_network(sam_map_resized)
        gamma, beta = torch.chunk(modulation, 2, dim=1)
        
        modulated = feat * (1 + gamma) + beta
        refined = self.post_process(modulated)
        return refined


class FinetuneSAM2HiResFilm(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
        # filter multiplcation
        self.film_module = SAMFiLMRefinement(32, target_size=256) 
    
    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        feat_s0 = self.film_module(feat_s0, sam_map_expanded)
        return feat_s0, feat_s1


class AdaptiveRefinement(nn.Module):
    def __init__(self, in_channels, target_size=256):
        super().__init__()
        self.target_size = target_size
        
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        self.spatial_refine = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels)
        )
        
    def forward(self, feat, sam_map):
        # Resize SAM map to fixed size
        sam_map_resized = F.interpolate(
            sam_map,
            size=(self.target_size, self.target_size),
            mode='bilinear',
            align_corners=False
        )
        
        # Expand channels
        sam_map_resized = sam_map_resized.expand(-1, 1, -1, -1)
        
        combined = torch.cat([feat, sam_map_resized], dim=1)
        fused = self.fusion(combined)
        refined = self.spatial_refine(fused)
        return feat + refined


class FinetuneSAM2HiResAdaptive(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
        self.adaptive_module = AdaptiveRefinement(32, target_size=256)
    
    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        feat_s0 = self.adaptive_module(feat_s0, sam_map_expanded)
        return feat_s0, feat_s1


class FinetuneSAM2HiResAddtion(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()

    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        sam_map_256 = F.interpolate(sam_map_expanded, size=(256, 256), mode='bilinear', align_corners=False)
        feat_s0 = feat_s0 + sam_map_256
        return feat_s0, feat_s1
    
"""This model is just to test it actually does anything"""

class FinetuneSAM2GuassianHiRes(FinetuneSAM2HiRes):
    def __init__(self):
        super().__init__()
    
    def forward_sam(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # Get dimensions
        C, H, W = hsi.shape
    
        # Create coordinate grids
        y_coords = torch.arange(H, device=hsi.device)
        x_coords = torch.arange(W, device=hsi.device)
        y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
        # Initialize the combined map
        combined_map = torch.zeros((H, W), device=hsi.device)
    
        # Set sigma for the Gaussian (you can adjust this or make it a parameter)
        sigma = min(H, W) / 20  # Example: scale sigma with image size
    
        # Create a Gaussian at each point and combine them
        for y, x in points:
            # Calculate squared distances from current point
            squared_dist = (y_grid - y)**2 + (x_grid - x)**2
            
            # Create Gaussian map
            gaussian_map = torch.exp(-squared_dist / (2 * sigma**2))
            
            # Add to combined map (using max to prevent overflow)
            combined_map = torch.maximum(combined_map, gaussian_map)
    
        return combined_map


"""
This PerSAM...
https://github.com/ZrrSkywalker/Personalize-SAM
"""


# class PerSam2(BaseModel):
#     def __init__(self):
#         super().__init__()
#         self.predictor = PerSAM2ImagePredictor
    
#     def forward_sam2_embedding(self, rgb: PIL.Image):
#            self.predictor.set_image(rgb)
#            return self.predictor.get_image_embedding()
    
#     def forward_sam2_prompt(self, points: list[tuple[int, int]]):
#         point_coords = [(x, y) for y, x in points]
#         point_labels = np.array([1] * len(points))
#         box = None
#         mask_input = None
#         normalize_coords = True

#         mask_input, unnorm_coords, labels, unnorm_box = self.predictor._prep_prompts(
#             point_coords, point_labels, box, mask_input, normalize_coords
#         )

#         concat_points = (unnorm_coords, labels)
#         sparse_embeddings, dense_embeddings = self.predictor.model.sam_prompt_encoder(
#             points=concat_points,
#             boxes=unnorm_box,
#             masks=mask_input,
#         )
#         return sparse_embeddings, dense_embeddings
    
#     def forward(self, _: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
#         with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
#             image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
#             sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(points)

#             high_res_features = [
#                 feat_level[-1].unsqueeze(0)
#                 for feat_level in self.predictor._features["high_res_feats"]
#             ]
#             low_res_masks, iou_predictions, _, _ = self.predictor.model.sam_mask_decoder(
#                 image_embeddings=image_embeddings,
#                 image_pe=self.predictor.model.sam_prompt_encoder.get_dense_pe(),
#                 sparse_prompt_embeddings=sparse_embeddings,
#                 dense_prompt_embeddings=dense_embeddings,
#                 multimask_output=True,
#                 repeat_image=False,
#                 high_res_features=high_res_features,
#                 attn_sim=None,
#             )

#             masks = self.predictor._transforms.postprocess_masks(
#                 low_res_masks, self.sam_2._orig_hw[-1]
#             )

#             low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
#             # Squeeze batch dimension
#             iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
#             masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

#             # Sort IoU predictions and select the best mask
#             sorted_ind = torch.argsort(iou_predictions, descending=True)
#             mask = masks[sorted_ind[0]]  # Select mask with highest IoU
#             return mask

#     def convert_to_sim(self, x):
#         return torch.sigmoid(x)


"""
max and min of cosine is wrong
"""
# class PerSam2SAM(PerSam2):
#     def __init__(self):
#         super().__init__()
    
#     def forward_cosine(self, hsi: torch.tensor, points: list[tuple[int, int]]):
#         # reshape to right size
#         C, H, W = hsi.shape
#         ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
#         x2 = hsi.reshape(C, H*W).t()
    
#         # normalize reference spectra
#         ref_spectra = ref_spectra / torch.norm(ref_spectra, dim=1, keepdim=True)
    
#         # normalize all image spectra
#         x2 = x2 / torch.norm(x2, dim=1, keepdim=True)
    
#         # compute cosine similarity (dot product of normalized vectors)
#         out = torch.mm(ref_spectra, x2.t())
    
#         # if multiple reference points, take max similarity
#         if out.shape[0] > 1:
#             out = torch.max(out, dim=0)[0]
        
#         # replace NaN values with minimum non-NaN similarity
#         min_val = nanmin(out, infill_value=-1)
#         out = torch.nan_to_num(out, nan=min_val)
#         return out.reshape(H, W)
        
    
#     def forward(self, hsi: torch.tensor, rgb: PIL.Image, points: list[tuple[int, int]]):
#         with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
#             image_embeddings = self.forward_sam2_embedding(rgb)[-1].unsqueeze(0)
#             sparse_embeddings, dense_embeddings = self.forward_sam2_prompt(points)

#             high_res_features = [
#                 feat_level[-1].unsqueeze(0)
#                 for feat_level in self.predictor._features["high_res_feats"]
#             ]

#             sim = self.forward_cosine(hsi, points)
#             sim = sim.unsqueeze(0).unsqueeze(0)
#             sim = F.interpolate(sim, scale_factor=4, mode="bilinear")
#             # sim = processor.post_process_masks(sim.unsqueeze(1),
#             #                                    original_sizes=inputs["original_sizes"].tolist(),
#             #                                    reshaped_input_sizes=inputs["reshaped_input_sizes"].tolist(),
#             #                                    binarize=False)
#             sim = sim[0].squeeze()


#             low_res_masks, iou_predictions, _, _ = self.predictor.model.sam_mask_decoder(
#                 image_embeddings=image_embeddings,
#                 image_pe=self.predictor.model.sam_prompt_encoder.get_dense_pe(),
#                 sparse_prompt_embeddings=sparse_embeddings,
#                 dense_prompt_embeddings=dense_embeddings,
#                 multimask_output=True,
#                 repeat_image=False,
#                 high_res_features=high_res_features,
#                 attn_sim=sim,
#             )

#             masks = self.predictor._transforms.postprocess_masks(
#                 low_res_masks, self.sam_2._orig_hw[-1]
#             )

#             low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
#             # Squeeze batch dimension
#             iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
#             masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

#             # Sort IoU predictions and select the best mask
#             sorted_ind = torch.argsort(iou_predictions, descending=True)
#             mask = masks[sorted_ind[0]]  # Select mask with highest IoU
#             return mask

class TesterFinetuneSAM2HiRes(FinetuneSAM2):
    """
    This model combines high res features with Equalized SAM,
    During deconvolution, perhaps the model can learn to use SAM. 
    """
    def __init__(self):
        super().__init__()
        # compute angles
        self.compute_angles = spectral_angle_torch
        # self.equalize = torch.compile(equalize_histogram)
        self.equalize = equalize_histogram
        self.reduction = lambda x: torch.max(x, dim=0)[0]
    
    def forward_sam(self, hsi: torch.tensor, points: list[tuple[int, int]]):
        # reshape to right size
        C, H, W = hsi.shape
        ref_spectra = torch.stack([hsi[:, y, x] for y, x in points], dim=1).t()
        x2 = hsi.reshape(C, H*W).t()
        # compute output
        out = self.compute_angles(ref_spectra, x2)
        out = torch.nan_to_num(out, nan=math.pi)
        out = self.equalize(out)  # apply equalization
        out = 1 - (out / math.pi)
        out = self.reduction(out)
        return out.reshape(H, W)
    
    def combine_hi_res(self, feat_s0: torch.tensor, feat_s1: torch.tensor, sam_map: torch.tensor):
        """
        Expects feat_s0: [torch.Size([1, 32, 256, 256]),
        expects feat_s1: [torch.Size([1, 64, 128, 128])]
        expects sam_map: H, W
        """
        sam_map_expanded = sam_map.unsqueeze(0).unsqueeze(0) 
        sam_map_256 = F.interpolate(sam_map_expanded, size=(256, 256), mode='bilinear', align_corners=False)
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
            ] #[torch.Size([1, 32, 256, 256]), torch.Size([1, 64, 128, 128])]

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
                high_res_features=[feat_s0, feat_s1]
            )

            masks = self.sam_2._transforms.postprocess_masks(
                low_res_masks, self.sam_2._orig_hw[-1]
            )

            low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # Squeeze batch dimension
            iou_predictions = iou_predictions.squeeze(0)  # Shape: [3]
            masks = masks.squeeze(0)                      # Shape: [3, 824, 512]

            # Sort IoU predictions and select the best mask
            sorted_ind = torch.argsort(iou_predictions, descending=True)
            mask = masks[sorted_ind[0]]  # Select mask with highest IoU
            return mask