import torch
import torch.nn as nn


class FuseLoss(nn.Module):
    def __init__(self, ignore_classes: list | None = None, smooth=1e-6):
        super().__init__()
        self.ignore_classes = ignore_classes if ignore_classes is not None else []
        self.smooth = smooth

        # BCEWithLogitsLoss handles raw logits directly
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')

    def dice_loss(self, logits, targets):
        probs = torch.sigmoid(logits)  # Convert logits to probabilities
        targets = targets.float()

        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()

        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice_score  # Dice Loss = 1 - Dice Coefficient

    def forward(self, x: torch.Tensor, label: torch.Tensor, tgt_class: int):
        """
        Args:
            x (torch.Tensor): Model logits (not softmaxed), shape [B, H, W] or [H, W]
            label (torch.Tensor): Ground truth labels, shape [B, H, W] or [H, W]
            tgt_class (int): The specific class we're calculating the loss for
        """
        # Flatten tensors for loss calculation
        logits_flat = x.flatten()
        label_flat = label.flatten()

        # if partial remove unlablled regions
        if self.ignore_classes:
            valid_mask = torch.ones_like(label_flat)
            for cls_ in self.ignore_classes:
                valid_mask[label_flat == cls_] = 0
            valid_mask = valid_mask.to(torch.bool)
            logits_flat = logits_flat[valid_mask]
            label_flat = label_flat[valid_mask]
        
        # Skip loss if no valid pixels remain
        if label_flat.numel() == 0:
            return torch.tensor(0.0, device=x.device, requires_grad=True)

        # Create binary mask for the target class (foreground/background)
        binary_label = (label_flat == tgt_class).float()

        # Compute Dice Loss
        dice = self.dice_loss(logits_flat, binary_label)

        # Compute BCE Loss
        bce = self.bce_loss(logits_flat, binary_label)
        return dice, bce


if __name__ == "__main__":
    # Example logits and labels
    logits = torch.randn(1, 64, 64, requires_grad=True).cuda()
    labels = torch.randint(0, 4, (1, 64, 64)).cuda()  # Classes 0-3

    # Ignore class 0 during loss computation
    loss_fn = FuseLoss(ignore_classes=[0]).cuda()

    # Loss for class 1
    loss_class_1 = loss_fn(logits, labels, tgt_class=1)
    print(f"Loss for class 1: {loss_class_1.item():.4f}")

    # Loss for class 3
    loss_class_3 = loss_fn(logits, labels, tgt_class=3)
    print(f"Loss for class 3: {loss_class_3.item():.4f}")