from abc import ABC

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)


class BaseMetricKeeper(ABC):
    """Example methods that should exist in our Metric Keeper"""

    def reset(self):
        raise NotImplementedError()

    def compute_overall(self):
        raise NotImplementedError()

    def __call__(self, *args, **kwgs):
        raise NotImplementedError()


class MetricKeeper(BaseMetricKeeper):
    """
    Implements metrics for segementation datasets with full or sparse,
    segmentations.
    """

    def __init__(
        self, classes: list, ignore_classes: list = None, partial: bool = False
    ):
        # set params
        self.classes = classes
        self.num_classes = len(self.classes)
        self.ignore_classes = ignore_classes if ignore_classes is not None else []
        self.partial = partial
        # metrics we want to store
        self.target_metrics = [
            "auprc",
            "auroc",
            "au_iou",
            "au_dice",
            "max_iou",
            "max_dice",
            "iou@0.5",
            "dice@0.5",
        ]
        # reset
        self.reset()

    def reset(self):
        # set up class metrics
        self.results = {
            cls: {m: [] for m in self.target_metrics} for cls in self.classes
        }
        # ignore classes
        for cls in self.ignore_classes:
            self.results.pop(cls)

    def compute_overall(self):
        results = {}
        for cls in self.results.keys():
            results[cls] = {}
            for metric in self.target_metrics:
                values = torch.tensor(self.results[cls][metric])
                results[cls][metric] = {
                    "mean": torch.mean(values),
                    "std": torch.std(values),
                }
        return results

    def __call__(
        self,
        similarity_map: torch.tensor,
        label_map: torch.tensor,
        target_label: torch.tensor,
        no_store: bool = False,
    ):
        """
        Compute all metrics with option to exclude regions if self.partial and self.ignore_class

        Args:
            similarity_map: Tensor of predicted similarity scores (e.g., logits or probabilities)
            label_map: Tensor of ground-truth labels
            target_label: Class index to evaluate
        """
        assert target_label not in self.ignore_classes, (
            "Can't compute on ignored classes"
        )
        # flatten for metrics
        similarity_flat = (similarity_map).flatten()
        label_flat = (label_map).flatten()

        # if partial remove unlablled regions
        if self.partial:
            valid_mask = torch.ones_like(label_flat)
            for cls_ in self.ignore_classes:
                valid_mask[label_flat == cls_] = 0
            valid_mask = valid_mask.to(torch.bool)
            similarity_flat = similarity_flat[valid_mask]
            label_flat = label_flat[valid_mask]

        # foreground / background by target class
        label_flat = label_flat == target_label
        target = label_flat.float()

        # here we compute metrics for image over lots of thresolds
        thresholds = torch.arange(0, 1.001, 0.001)
        # Initialize metric arrays
        tpr = torch.zeros_like(thresholds)
        fpr = torch.zeros_like(thresholds)
        iou = torch.zeros_like(thresholds)
        dice = torch.zeros_like(thresholds)

        # compute metrics for each thresholds
        for i, thresh in enumerate(thresholds):
            pred = (similarity_flat > thresh).float()

            # confusion metrics
            tp = torch.sum(pred * target)
            fp = torch.sum(pred * (1 - target))
            fn = torch.sum((1 - pred) * target)
            # tn = torch.sum((1 - pred) * (1 - target))

            # compute metrics
            iou[i] = tp / (tp + fp + fn + 1e-6)
            dice[i] = 2 * tp / (2 * tp + fp + fn + 1e-6)
            if thresh.item() == 0.5:
                iou_half = iou[i]
                dice_half = dice[i]

        # au-iou
        sorted_idx = torch.argsort(thresholds)
        iou_sorted = iou[sorted_idx]
        thresholds_sorted = thresholds[sorted_idx]
        au_iou = torch.trapz(iou_sorted, thresholds_sorted)

        # au-dice
        sorted_idx = torch.argsort(thresholds)
        dice_sorted = dice[sorted_idx]
        thresholds_sorted = thresholds[sorted_idx]
        au_dice = torch.trapz(dice_sorted, thresholds_sorted)

        # max IOU
        max_iou = torch.max(iou)

        # max DICE
        max_dice = torch.max(dice)

        # scikit-stuff
        # Calculate ROC curve and ROC area
        label_flat = label_flat.cpu().numpy()
        target = target.cpu().numpy()
        assert len(np.unique(target)) > 1, (
            f"need at least two classes {np.unique(target)}"
        )
        fpr, tpr, roc_thresholds = roc_curve(target, label_flat)
        roc_auc = auc(fpr, tpr)

        # Calculate Precision-Recall curve and average precision
        precision, recall, pr_thresholds = precision_recall_curve(target, label_flat)
        average_precision = average_precision_score(target, label_flat)

        # metrics to return
        metrics = {
            "thresholds": thresholds,
            "roc_thresholds": roc_thresholds,
            "pr_thresholds": pr_thresholds,
            "precision": precision,
            "recall": recall,
            "tpr": tpr,
            "fpr": fpr,
            "iou": iou,
            "dice": dice,
            "auprc": average_precision,
            "auroc": roc_auc,
            "au_iou": au_iou,
            "au_dice": au_dice,
            "max_iou": max_iou,
            "max_dice": max_dice,
            "iou@0.5": iou_half,
            "dice@0.5": dice_half,
        }

        for k, v in metrics.items():
            if torch.is_tensor(v):
                assert torch.isnan(v).sum() == 0, f"{k} can't be nan"
            if isinstance(v, np.ndarray):
                assert np.isnan(v).sum() == 0, f"{k} can't be nan"

        # this is useful if we just want the metrics
        if no_store:
            return metrics

        # target_metrics
        for m in self.target_metrics:
            self.results[target_label.item()][m].append(metrics[m])
        # finally return metrics
        return metrics


def create_similarity_figure(
    rgb: np.array,
    sim: np.array,
    label_rgb: np.array,
    points: list[tuple[int, int]],
    title: str = None,
):
    """
    :param: label: (h, w) with gt labels
    :param: sim: (h, w) similarity map
    :param: target_indice: location of target spectrum
    :param: title: possible title
    :return: fig: figure
    """
    fig, axs = plt.subplots(1, 4, figsize=(10, 3), constrained_layout=True)
    # plot labelmap with point
    axs[0].imshow(rgb)
    axs[0].axis(False)
    for x, y in points:
        axs[0].plot(y, x, "ro")
    # plot similarity map
    # Use median as vmin
    im = axs[1].imshow(sim, cmap="magma", vmin=0, vmax=1)
    fig.colorbar(im, ax=axs[1], pad=0)
    axs[1].axis(False)
    axs[2].imshow(label_rgb)
    axs[2].axis(False)

    # vmin = np.median(sim)
    # if too many zeroes take up too much dynamic range
    vmin = np.median(sim[sim != 0])
    vmax = np.max(sim)

    im2 = axs[3].imshow(sim, cmap="magma", vmin=vmin, vmax=vmax)
    fig.colorbar(im2, ax=axs[3], pad=0)
    if title:
        fig.suptitle(title)
    return fig


def plot_performance_curves(metrics: dict, title: str = None):
    """
    Plot ROC, PR and IOU/DICE curves from given metrics dictionary.

    Args:
        metrics (dict): Dictionary containing metrics and thresholds
    """
    # Create figure with 3 subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    # ROC Curve
    ax1.plot(metrics["fpr"], metrics["tpr"])
    ax1.plot([0, 1], [0, 1], "k--")  # diagonal line
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC Curve (AUROC = {metrics['auroc']:.3f})")
    ax1.grid(True)

    # PR Curve
    ax2.plot(metrics["recall"], metrics["precision"])
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall Curve (AUPRC = {metrics['auprc']:.3f})")
    ax2.grid(True)

    # IOU/DICE Curve
    ax3.plot(metrics["thresholds"], metrics["iou"], label="IOU")
    ax3.plot(metrics["thresholds"], metrics["dice"], label="DICE")
    ax3.set_xlabel("Threshold")
    ax3.set_ylabel("Score")
    ax3.set_title(
        f"IOU/DICE vs Threshold\nMax IOU = {metrics['max_iou']:.3f}, Max DICE = {metrics['max_dice']:.3f}"
    )
    ax3.legend()
    ax3.grid(True)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    return fig


def create_quadrant_label_map(height=256, width=256):
    # Create a zero matrix of size 256x256
    label_map = np.zeros((height, width), dtype=int)

    # Calculate middle points
    mid_h = height // 2
    mid_w = width // 2

    # Fill quadrants
    label_map[0:mid_h, 0:mid_w] = 0  # Top left quadrant
    label_map[0:mid_h, mid_w:] = 1  # Top right quadrant
    label_map[mid_h:, 0:mid_w] = 2  # Bottom left quadrant
    label_map[mid_h:, mid_w:] = 3  # Bottom right quadrant

    return label_map


if __name__ == "__main__":
    # test_metric_keeper()
    keeper = MetricKeeper(
        classes=list(range(4)), partial=True, ignore_classes=[0]
    )  # , partial=False, ignore_classes=[0])
    sim = torch.randn((256, 256))
    sim = torch.clamp(sim, 0.0, 1.0)
    label = torch.tensor(create_quadrant_label_map())
    output = keeper(sim, label, target_label=torch.tensor(2))
    fig = plot_performance_curves(output)
    # fig = create_similarity_figure
    print(output)
