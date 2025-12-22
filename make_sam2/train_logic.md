```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

# --- Hyperparameters ---
num_epochs = 20
batch_size = 8
learning_rate_decoder = 1e-4
learning_rate_spectral = 1e-3  # Higher LR for spectral projection if training from scratch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Loss Functions ---
def dice_loss(pred, target, smooth=1.0):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()

bce_loss = nn.BCEWithLogitsLoss()

# --- Optimizer Setup ---
# Freeze image encoder and prompt encoder
for param in sam_2_predictor.model.image_encoder.parameters():
    param.requires_grad = False
for param in sam_2_predictor.model.sam_prompt_encoder.parameters():
    param.requires_grad = False

# Trainable parameters: mask decoder + spectral projection
trainable_params = list(sam_2_predictor.model.sam_mask_decoder.parameters())
if train_spectral_projection:
    trainable_params += list(projection_layer.parameters())

optimizer = optim.Adam([
    {"params": sam_2_predictor.model.sam_mask_decoder.parameters(), "lr": learning_rate_decoder},
    {"params": projection_layer.parameters(), "lr": learning_rate_spectral}
])

# --- Training Loop ---
for epoch in range(num_epochs):
    sam_2_predictor.model.sam_mask_decoder.train()
    running_loss = 0.0

    for batch in tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
        # --- Load Data ---
        rgb_images = batch['rgb'].to(device)                        # Shape: [B, 3, H, W]
        spectral_maps = batch['spectral_similarity'].to(device)    # Shape: [B, 1, H, W]
        masks_gt = batch['mask'].to(device)                        # Ground truth masks: [B, 1, H, W]

        # --- Step 1: Get frozen image embeddings ---
        sam_2_predictor.set_image(rgb_images)
        image_embeddings = sam_2_predictor.get_image_embedding()  # Shape: [B, 256, 64, 64]

        # --- Step 2: Process spectral similarity map ---
        spectral_maps_resized = F.interpolate(spectral_maps, size=(64, 64), mode='bilinear', align_corners=False)
        spectral_features = projection_layer(spectral_maps_resized)  # Shape: [B, 256, 64, 64]

        # --- Step 3: Mask Decoder Forward Pass ---
        high_res_features = [
            feat_level[-1].unsqueeze(0)
            for feat_level in sam_2_predictor._features["high_res_feats"]
        ]

        # Fusion: Add spectral features to dense embeddings (or replace if no prompt encoder)
        dense_embeddings = spectral_features  # Replace prompt encoder output
        sparse_embeddings = None              # Skip if not using point/box prompts

        low_res_masks, iou_predictions, _, _ = sam_2_predictor.model.sam_mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=sam_2_predictor.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
            repeat_image=False,
            high_res_features=high_res_features
        )

        # --- Step 4: Loss Calculation ---
        loss_dice = dice_loss(low_res_masks, masks_gt)
        loss_bce = bce_loss(low_res_masks, masks_gt)
        loss = 0.5 * loss_dice + 0.5 * loss_bce  # Weighted combination

        # --- Step 5: Backpropagation ---
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_dataloader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

    # --- Validation (Optional) ---
    sam_2_predictor.model.sam_mask_decoder.eval()
    with torch.no_grad():
        val_loss = 0
        for batch in val_dataloader:
            rgb_images = batch['rgb'].to(device)
            spectral_maps = batch['spectral_similarity'].to(device)
            masks_gt = batch['mask'].to(device)

            # Forward pass
            sam_2_predictor.set_image(rgb_images)
            image_embeddings = sam_2_predictor.get_image_embedding()
            spectral_maps_resized = F.interpolate(spectral_maps, size=(64, 64), mode='bilinear')
            spectral_features = projection_layer(spectral_maps_resized)

            low_res_masks, _, _, _ = sam_2_predictor.model.sam_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=sam_2_predictor.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=None,
                dense_prompt_embeddings=spectral_features,
                multimask_output=False,
                repeat_image=False,
                high_res_features=high_res_features
            )

            # Validation loss
            val_loss += dice_loss(low_res_masks, masks_gt).item()

        print(f"Validation Loss: {val_loss / len(val_dataloader):.4f}")
```