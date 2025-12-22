import copy
import gc
import os
import time
from abc import ABC
from collections import defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from skimage.measure import label
from torch.utils.data import DataLoader
from tqdm import tqdm

import settings
import utils
import wandb
from datasets import (
    BaseDataset,
    HeiporDataset,
    HibDataset,
    MsiDataset,
    SlimbrainHeadwallLinescan,
    SlimbrainXimeaSnapshot,
)
from loss_functions import FuseLoss
from metrics import MetricKeeper, create_similarity_figure, plot_performance_curves
from models import BaseModel
from transforms import choose_transforms


class BaseTrainer(ABC):
    def __init__(self, model: Any, hparams: dict, logger: Any = None):
        self.logger = logger

    def prepare(self):
        raise NotImplementedError()

    def fit(self):
        raise NotImplementedError()

    def test(self):
        raise NotImplementedError()

    def fit_test(
        self,
        chosen_fold: int = None,
        from_pretrained: bool = False,
        test_only: bool = False,
        val_only: bool = False,
    ):
        raise NotImplementedError()

    def get_device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"


class SpectralSpatialHib(BaseTrainer):
    def __init__(self, model: Any, hparams: dict, logger: Any = None):
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.model = model
        self.logger = logger
        self.hparams = hparams
        self.num_folds = 5
        self.fold_paths = [
            os.path.join(hparams.get("fold_path"), f"fold_{idx}.json")
            for idx in range(self.num_folds)
        ]
        # on device
        self.device = self.get_device()
        self.model.to(self.device)
        # max_num_clics
        self.max_number_clicks = self.hparams.get("max_number_clicks")
        assert self.max_number_clicks

    def prepare(self):
        self.test_datasets = [
            HibDataset(
                json_path=self.fold_paths[i],
                stage="test",
                transform=None,
                return_rgb=True,
                return_label_rgb=True,
            )
            for i in range(self.num_folds)
        ]

        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]

    def fit(self):
        pass

    def get_largest_cc(self, x: np.array):
        labels = label(x)
        largest_cc = labels == np.argmax(np.bincount(labels[x]))
        return largest_cc

    def get_largest_cc_center(self, foreground):
        largest_cc = self.get_largest_cc(foreground)
        y_indices, x_indices = np.where(largest_cc)
        center_y = int(np.mean(y_indices))
        center_x = int(np.mean(x_indices))

        if not largest_cc[center_y, center_x]:
            distances = np.abs(y_indices - center_y)[:] + np.abs(x_indices - center_x)
            closest_idx = np.argmin(distances.ravel())  # Get single index
            center_y, center_x = (
                int(y_indices[closest_idx]),
                int(x_indices[closest_idx]),
            )

        return [center_y, center_x]

    def random_labeled_pixel(self, label, cls):
        coords = np.argwhere(label == cls)
        if len(coords) == 0:
            return None
        random_idx = self.rng.choice(len(coords))
        return tuple(coords[random_idx])

    def compute_next_pixel(
        self, sim: torch.tensor, foreground: torch.tensor, clicks: list[tuple[int, int]]
    ):
        # find the least similar pixel that belongs to the foreground class
        # can not be in clicks
        # Create click mask
        click_mask = torch.zeros_like(sim, dtype=torch.bool)
        for i, j in clicks:
            click_mask[i, j] = True

        # Mask out non-foreground pixels and existing clicks
        sim_masked = sim.clone()
        sim_masked[~foreground] = float("inf")
        sim_masked[click_mask] = float("inf")

        # Find pixel with minimum similarity
        min_i, min_j = torch.where(sim_masked == sim_masked.min())
        # Check if any pixels were found
        if len(min_i) == 0:
            return None
        # If multiple minimum points exist, choose deterministically
        if len(min_i) > 1:
            # Choose the point closest to the image center
            h, w = sim.shape
            center_y, center_x = h // 2, w // 2
            distances = (min_i - center_y).float() ** 2 + (
                min_j - center_x
            ).float() ** 2
            min_idx = torch.argmin(distances)
            return int(min_i[min_idx].item()), int(min_j[min_idx].item())
        # else just the minimum
        return int(min_i[0].item()), int(min_j[0].item())

    def unpack_dataset(self, sample):
        x, y = sample
        x = x.to(self.device)
        label = y["label"].to(self.device)
        rgb = y["rgb"]
        label_rgb = y["label_rgb"]
        return x, label, rgb, label_rgb

    def test(
        self, model: BaseModel, test_dataset: BaseDataset, test_name: str = "test"
    ):
        model.eval()
        time_stores = [[] for _ in range(self.max_number_clicks)]

        if torch.cuda.is_available():
            # deterministic kernel
            torch.cuda.synchronize()

        # Process dataset
        num_images = len(test_dataset)
        with torch.no_grad():
            for idx, sample in enumerate(tqdm(test_dataset)):
                # unpack
                x, label, rgb, label_rgb = self.unpack_dataset(sample)

                for cls in torch.tensor(
                    sorted(torch.unique(label).tolist()), device=label.device
                ):
                    if cls in test_dataset.ignore_classes:
                        continue

                    foreground = label == cls
                    center_i, center_j = self.get_largest_cc_center(
                        foreground.cpu().numpy()
                    )
                    clicks = [(center_i, center_j)]

                    for num_clicks in range(self.max_number_clicks):
                        t1 = time.time()
                        sim = model(x, rgb, clicks)
                        sim = model.convert_to_sim(sim)
                        time_stores[num_clicks].append(time.time() - t1)

                        computed_metrics = self.click_metric_stores[num_clicks](
                            sim, label, cls
                        )

                        if self.logger and (idx % (num_images // 4) == 0):
                            class_name = test_dataset.class_label_to_name(cls.item())
                            fig = create_similarity_figure(
                                rgb,
                                sim.detach().cpu().numpy(),
                                label_rgb,
                                clicks,
                                title=str(idx),
                            )
                            wandb.log(
                                {
                                    f"{test_name}_{class_name}/{num_clicks + 1}_clicks/Similarity Plot": wandb.Image(
                                        fig
                                    )
                                }
                            )
                            plt.close()

                            fig = plot_performance_curves(
                                computed_metrics, title=str(idx)
                            )
                            wandb.log(
                                {
                                    f"{test_name}_{class_name}/{num_clicks + 1}_clicks/Performance Curves": wandb.Image(
                                        fig
                                    )
                                }
                            )
                            plt.close()

                            # here we want the last layer hi res features
                            if hasattr(model, "get_feat_s0") and (num_clicks == 0):
                                feat_s0 = model.get_feat_s0()
                                # Check if feat_s0 exists and is a torch tensor with correct dimensions
                                if (
                                    feat_s0 is not None
                                    and isinstance(feat_s0, torch.Tensor)
                                    and feat_s0.size() == torch.Size([1, 32, 256, 256])
                                ):
                                    # Create a grid of the 32 feature maps
                                    # Normalize features
                                    features_normalized = torch.nn.functional.normalize(
                                        feat_s0[0], dim=(1, 2)
                                    )

                                    # Create a figure with 4x8 grid of subplots
                                    fig, axes = plt.subplots(4, 8, figsize=(20, 10))
                                    fig.suptitle("High Resolution Feature Maps")

                                    # Plot each feature map
                                    for jdx, ax in enumerate(axes.flat):
                                        if jdx < 32:  # We have 32 feature maps
                                            # Get the feature map and convert to numpy
                                            feature_map = (
                                                features_normalized[jdx].float().numpy()
                                            )

                                            # Plot on the corresponding subplot
                                            ax.imshow(feature_map, cmap="gray")
                                            ax.axis("off")  # Remove axes
                                            ax.set_title(f"Feature {jdx + 1}")

                                    # Adjust layout and add colorbar
                                    plt.tight_layout()

                                    # Log the figure to wandb
                                    wandb.log(
                                        {
                                            f"{test_name}_{class_name}/hi_res_features": wandb.Image(
                                                fig
                                            ),
                                            f"{test_name}_{class_name}/hi_res_features_shape": str(
                                                feat_s0.size()
                                            ),
                                        }
                                    )
                                    # Clean up
                                    plt.close(fig)
                                else:
                                    print(
                                        f"Warning: feat_s0 shape incorrect or not a torch tensor. Shape: {feat_s0.size() if hasattr(feat_s0, 'size') else None}"
                                    )
                        next_click = self.compute_next_pixel(sim, foreground, clicks)
                        if next_click is None:
                            print(
                                f"No more pixels to click at click number {num_clicks}."
                            )
                            break
                        clicks.append(next_click)

            if self.logger:
                # Log inference times
                for num_clicks, times in enumerate(time_stores):
                    wandb.log(
                        {
                            f"{test_name}_inference_time/clicks_{num_clicks + 1}": np.mean(
                                times
                            )
                        }
                    )

                # Compute overall metrics
                self.click_store_overalls = [
                    store.compute_overall() for store in self.click_metric_stores
                ]

                # Aggregate class metrics
                metrics_by_clicks = defaultdict(lambda: defaultdict(list))
                for num_clicks, store in enumerate(self.click_store_overalls):
                    class_metrics = defaultdict(lambda: defaultdict(dict))
                    macro_metrics = defaultdict(list)

                    # Collect metrics
                    for cls in store.keys():
                        class_name = test_dataset.class_label_to_name(cls)
                        for metric_name, values in store[cls].items():
                            class_metrics[class_name][metric_name] = values
                            macro_metrics[metric_name].append(values["mean"])

                    # Log once per class
                    for class_name, metrics in class_metrics.items():
                        for metric_name, values in metrics.items():
                            wandb.log(
                                {
                                    f"{test_name}_metrics/metrics/{num_clicks + 1}_clicks/{class_name}/mean_{metric_name}": values[
                                        "mean"
                                    ],
                                    f"{test_name}_metrics/metrics/{num_clicks + 1}_clicks/{class_name}/std_{metric_name}": values[
                                        "std"
                                    ],
                                }
                            )

                    # Log macro metrics once
                    for metric_name, values in macro_metrics.items():
                        wandb.log(
                            {
                                f"{test_name}_metrics/{num_clicks + 1}_clicks/macro/mean_{metric_name}": np.nanmean(
                                    values
                                ),
                                f"{test_name}_metrics/{num_clicks + 1}_clicks/macro/std_{metric_name}": np.nanstd(
                                    values
                                ),
                            }
                        )

                    # Add to metrics_by_clicks for plotting
                    for metric_name, values in macro_metrics.items():
                        metrics_by_clicks[metric_name]["values"].append(
                            np.nanmean(values)
                        )
                        metrics_by_clicks[metric_name]["clicks"].append(num_clicks + 1)

                # Create line plots using wandb.Table
                for metric_name, data in metrics_by_clicks.items():
                    table_data = [
                        [x, y] for (x, y) in zip(data["clicks"], data["values"])
                    ]
                    table = wandb.Table(data=table_data, columns=["clicks", "value"])
                    wandb.log(
                        {
                            f"{test_name}_plots/macro_{metric_name}_vs_clicks": wandb.plot.line(
                                table,
                                "clicks",
                                "value",
                                title=f"{metric_name} vs Number of Clicks",
                            )
                        }
                    )

    def fit_test(
        self,
        chosen_fold: int = None,
        from_pretrained: bool = False,
        test_only: bool = False,
        val_only: bool = False,
    ):
        for fold_num in range(self.num_folds):
            if chosen_fold and (fold_num != chosen_fold):
                continue
            print(f"Fold: {fold_num}")
            print("#" * 50)
            if self.logger:
                config = self.hparams.copy()
                config["fold"] = fold_num
                run_name = f"fold-{fold_num}"
                wandb.init(
                    project=settings.PROJECT_NAME,
                    group=self.hparams.get("GROUP_NAME"),
                    name=run_name,
                    job_type="fit",
                    config=config,
                )
            # test
            self.test(model=self.model, test_dataset=self.test_datasets[fold_num])
            # reset metrics
            for metric_store in self.click_metric_stores:
                metric_store.reset()
            if self.logger:
                wandb.finish()


class SpectralSpatialMsi(SpectralSpatialHib):
    def __init__(self, model: Any, hparams: dict, logger: Any = None):
        self.model = model
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.logger = logger
        self.hparams = hparams
        self.num_folds = 5
        self.fold_paths = utils.load_json(hparams.get("fold_path"))
        # on device
        self.device = self.get_device()
        self.model.to(self.device)
        self.transform = choose_transforms(hparams.get("transform", None))
        # max_num_clics
        self.max_number_clicks = self.hparams.get("max_number_clicks")
        assert self.max_number_clicks

    def prepare(self):
        self.test_datasets = [
            MsiDataset(
                self.fold_paths[f"fold_{i}"], stage="test", transform=self.transform
            )
            for i in range(self.num_folds)
        ]
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]


class SpectralSpatialHeipor(SpectralSpatialHib):
    def __init__(self, model: Any, hparams: dict, logger: Any = None):
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.model = model
        self.logger = logger
        self.hparams = hparams
        self.num_folds = 5
        # on device
        self.device = self.get_device()
        self.model.to(self.device)
        # max_num_clics
        self.max_number_clicks = self.hparams.get("max_number_clicks")
        assert self.max_number_clicks

    def prepare(self):
        self.test_datasets = [
            HeiporDataset(
                fold_num=i,
                stage="test",
                transform=None,
            )
            for i in range(self.num_folds)
        ]
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=False,
            )
            for _ in range(self.max_number_clicks)
        ]


class SpectralSpatialSlimbrain(SpectralSpatialHib):
    def __init__(self, model: Any, hparams: dict, logger: Any = None):
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.model = model
        self.logger = logger
        self.hparams = hparams
        self.num_folds = 5
        self.json_path = self.hparams.get("json_path")
        self.json = utils.load_json(self.json_path)
        self.dataset_root = self.hparams.get("dataset_root")
        # on device
        self.device = self.get_device()
        self.model.to(self.device)
        # max_num_clics
        self.max_number_clicks = self.hparams.get("max_number_clicks")
        assert self.max_number_clicks

    def prepare(self):
        if self.hparams.get("dataset_name") == "slimbrain_headwall":
            test_dataset = SlimbrainHeadwallLinescan
        elif self.hparams.get("dataset_name") == "slimbrain_ximea":
            test_dataset = SlimbrainXimeaSnapshot
        else:
            raise NotImplementedError()
        self.test_datasets = [
            test_dataset(
                dataset_root=self.dataset_root,
                folder_paths=self.json[str(i)],
                stage="test",
                transform=None,
            )
            for i in range(self.num_folds)
        ]
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]


def no_collate(batch):
    assert len(batch) == 1, "Batch size must be 1"
    return batch[0]


class PromptSAMFuseHib(SpectralSpatialHib):
    def __init__(self, model_fn: Any, hparams: dict, logger: Any = None):
        self.model_fn = model_fn
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.hparams = hparams
        self.num_folds = 5
        self.fold_paths = [
            os.path.join(hparams.get("fold_path"), f"fold_{idx}.json")
            for idx in range(self.num_folds)
        ]
        # on device
        self.device = self.get_device()
        # logger
        self.logger = logger
        # optimization
        self.num_epochs = hparams.get("num_epochs")
        self.batch_size = hparams.get("batch_size")
        self.learning_rate_decoder = float(hparams.get("learning_rate_decoder", False))
        self.learning_rate_spectra = float(hparams.get("learning_rate_spectra", False))
        self.max_number_clicks = int(hparams.get("max_number_clicks", False))
        self.transform = choose_transforms(hparams.get("transform", None))
        self.model_name = self.hparams.get("model_name")
        if "finetune" in self.model_name:
            self.save_decoder_weights = True
        else:
            self.save_decoder_weights = False

    def prepare(self):
        self.train_datasets = [
            HibDataset(
                json_path=self.fold_paths[i],
                stage="train",
                transform=self.transform,
                return_rgb=True,
                return_label_rgb=True,
            )
            for i in range(self.num_folds)
        ]
        self.train_loaders = [
            DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=no_collate,
                generator=torch.Generator().manual_seed(
                    self.seed + fold_idx
                ),  # for different shuffling
            )
            for fold_idx, train_dataset in enumerate(self.train_datasets)
        ]

        self.val_datasets = [
            HibDataset(
                json_path=self.fold_paths[i],
                stage="validation",
                transform=None,
                return_rgb=True,
                return_label_rgb=True,
            )
            for i in range(self.num_folds)
        ]
        self.test_datasets = [
            HibDataset(
                json_path=self.fold_paths[i],
                stage="test",
                transform=None,
                return_rgb=True,
                return_label_rgb=True,
            )
            for i in range(self.num_folds)
        ]
        self.validation_metric_store = MetricKeeper(
            classes=self.test_datasets[0].classes, partial=True
        )
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]
        self.loss_fn = FuseLoss(ignore_classes=self.val_datasets[0].ignore_classes)

    def train(
        self,
        model: BaseModel,
        optimizer: optim,
        scheduler: optim.lr_scheduler,
        train_loader: DataLoader,
        val_dataset: BaseDataset,
        fold_num: int,
        val_only: bool = False,
        save_models: bool = True,
    ):
        """Main training function"""
        if self.logger:
            wandb.config.update(
                {"num_epochs": self.num_epochs, "max_clicks": self.max_number_clicks}
            )

        best_val_loss = float("inf")
        best_model = None

        """Saving models"""
        if save_models:
            save_dir = self.hparams.get("save_dir", "tmp")
            dataset_name = self.hparams.get("dataset_name")
    
            # ✅ Get the model's string representation (e.g., its class name)
            model_name = str(model) 

            # Create a specific directory for this run, now including the model name
            run_save_path = os.path.join(save_dir, model_name, dataset_name, f"fold_{fold_num}")
            os.makedirs(run_save_path, exist_ok=True)
    
            best_model_path = os.path.join(run_save_path, "best_model.pt")
            last_model_path = os.path.join(run_save_path, "last_model.pt")

        for epoch in range(self.num_epochs):
            # Training phase
            if not val_only:
                avg_train_loss, avg_train_bce_loss, avg_train_dice_loss = (
                    self.train_epoch(
                        model, optimizer, scheduler, train_loader, val_dataset, epoch
                    )
                )

            # Validation phase
            avg_val_loss, avg_val_bce_loss, avg_val_dice_loss = self.val_epoch(
                model, val_dataset, epoch
            )

            # Log epoch metrics
            if self.logger:
                log_dict = {
                    "epoch": epoch,
                    "val_epoch_loss": avg_val_loss,
                    "val_epoch_bce_loss": avg_val_bce_loss,
                    "val_epoch_dice_loss": avg_val_dice_loss,
                }
                if not val_only:
                    log_dict.update(
                        {
                            "train_epoch_loss": avg_train_loss,
                            "train_epoch_bce_loss": avg_train_bce_loss,
                            "train_epoch_dice_loss": avg_train_dice_loss,
                        }
                    )
                wandb.log(log_dict)

            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model = copy.deepcopy(model).cpu()
                if save_models:
                    # Using the new save_model signature with a specific path
                    model.save_model(
                        save_path=best_model_path,
                        val_loss=best_val_loss,
                        dataset_name=dataset_name
                    )

            if save_models:
                # The avg_val_loss here is from the last completed epoch
                model.save_model(
                    save_path=last_model_path,
                    val_loss=avg_val_loss,
                    dataset_name=dataset_name
                )
        # Cleanup
        model.cpu()
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        return best_model, best_val_loss

    def train_epoch(
        self,
        model: BaseModel,
        optimizer: optim,
        scheduler: optim.lr_scheduler,
        train_loader: DataLoader,
        val_dataset: BaseDataset,
        epoch: int,
    ):
        """Training epoch with per-class separation but multi-click gradient accumulation"""
        model.train()
        running_loss = 0.0
        running_bce_loss = 0.0
        running_dice_loss = 0.0
        train_length = len(train_loader.dataset)

        for idx, sample in enumerate(
            tqdm(train_loader, desc=f"Training: epoch {epoch + 1}/{self.num_epochs}")
        ):
            x, label, rgb, label_rgb = self.unpack_dataset(sample)
            x, label = x.to(self.device), label.to(self.device)

            # Get unique classes for this sample
            unique_classes = [
                cls
                for cls in torch.unique(label).tolist()
                if cls not in val_dataset.ignore_classes
            ]

            if not unique_classes:
                continue

            batch_loss = 0.0
            batch_bce_loss = 0.0
            batch_dice_loss = 0.0

            # Process each class separately with gradient accumulation over clicks
            for cls in unique_classes:
                foreground = label == cls

                # Get predefined initial click position
                initial_click = self._get_predefined_click(label, cls, train=True)
                if not initial_click:
                    continue

                optimizer.zero_grad()  # Reset gradients for this class

                # Accumulate gradients over all clicks for this class
                clicks = [initial_click]
                class_total_loss = 0.0
                class_total_bce_loss = 0.0
                class_total_dice_loss = 0.0
                click_losses = []
                click_losses_bce = []
                click_losses_dice = []

                for click_num in range(self.max_number_clicks):
                    # Forward pass for current click sequence
                    logits = model(x, rgb, clicks)
                    dice_loss, bce_loss = self.loss_fn(
                        logits, label, tgt_class=int(cls)
                    )
                    combined_loss = 0.5 * dice_loss + 0.5 * bce_loss

                    # Accumulate losses for this class
                    class_total_loss += combined_loss
                    class_total_bce_loss += bce_loss
                    class_total_dice_loss += dice_loss
                    click_losses.append(combined_loss)
                    click_losses_bce.append(bce_loss)
                    click_losses_dice.append(dice_loss)

                    # Log individual click losses
                    if self.logger:
                        wandb.log(
                            {
                                f"train_click_{click_num + 1}_loss": combined_loss.item(),
                                f"train_click_{click_num + 1}_bce_loss": bce_loss.item(),
                                f"train_click_{click_num + 1}_dice_loss": dice_loss.item(),
                                "epoch": epoch,
                                "batch": idx,
                                "class": cls,
                            }
                        )

                    # Optional: Log visualization for first click
                    sim = model.convert_to_sim(logits)
                    if click_num == 0 and self._should_log_training_viz(
                        epoch, idx, train_length
                    ):
                        self._log_training_figure(
                            rgb,
                            sim,
                            label_rgb,
                            clicks,
                            val_dataset.class_label_to_name(cls),
                            idx,
                            click_num,
                        )

                    # Compute next click for subsequent iterations
                    if click_num < self.max_number_clicks - 1:
                        next_click = self.compute_next_pixel(sim, foreground, clicks)
                        clicks.append(next_click)

                # Average the accumulated loss over clicks for this class
                class_avg_loss = class_total_loss / self.max_number_clicks
                class_avg_bce_loss = class_total_bce_loss / self.max_number_clicks
                class_avg_dice_loss = class_total_dice_loss / self.max_number_clicks

                # Single backward pass for all clicks of this class
                class_avg_loss.backward()
                optimizer.step()

                # Accumulate for batch logging
                batch_loss += class_avg_loss.item()
                batch_bce_loss += class_avg_bce_loss.item()
                batch_dice_loss += class_avg_dice_loss.item()

                # Log per-class metrics
                if self.logger:
                    wandb.log(
                        {
                            f"train_class_{cls}_loss": class_avg_loss.item(),
                            f"train_class_{cls}_bce_loss": class_avg_bce_loss.item(),
                            f"train_class_{cls}_dice_loss": class_avg_dice_loss.item(),
                            "epoch": epoch,
                            "batch": idx,
                        }
                    )

            scheduler.step()

            # Normalize batch metrics by number of classes
            if unique_classes:
                batch_loss /= len(unique_classes)
                batch_bce_loss /= len(unique_classes)
                batch_dice_loss /= len(unique_classes)

            running_loss += batch_loss
            running_bce_loss += batch_bce_loss
            running_dice_loss += batch_dice_loss

            # Log batch metrics
            if self.logger:
                wandb.log(
                    {
                        "train_batch_loss": batch_loss,
                        "train_batch_bce_loss": batch_bce_loss,
                        "train_batch_dice_loss": batch_dice_loss,
                        "learning_rate": scheduler.get_last_lr()[0],
                        "epoch": epoch,
                        "batch": idx,
                        "num_classes": len(unique_classes),
                    }
                )

                # Log weights less frequently to reduce overhead
                if idx % max(1, len(train_loader) // 4) == 0:
                    self._log_weights(model)

            # Cleanup
            del x, label, rgb, label_rgb
            torch.cuda.empty_cache()

        # Calculate averages
        num_batches = len(train_loader.dataset)
        return (
            running_loss / num_batches,
            running_bce_loss / num_batches,
            running_dice_loss / num_batches,
        )

    def val_epoch(self, model: BaseModel, val_dataset: BaseDataset, epoch: int):
        """Validation epoch"""
        model.eval()
        if self.validation_metric_store:
            self.validation_metric_store.reset()

        val_running_loss = 0.0
        val_running_bce_loss = 0.0
        val_running_dice_loss = 0.0

        with torch.no_grad():
            for idx, sample in enumerate(
                tqdm(
                    val_dataset, desc=f"Validation: epoch {epoch + 1}/{self.num_epochs}"
                )
            ):
                x, label, rgb, label_rgb = self.unpack_dataset(sample)
                x, label = x.to(self.device), label.to(self.device)

                val_sample_loss = 0.0
                val_sample_bce_loss = 0.0
                val_sample_dice_loss = 0.0
                num_classes = 0

                for cls in torch.unique(label):
                    if cls in val_dataset.ignore_classes:
                        continue

                    foreground = label == cls
                    if len(torch.unique(foreground)) == 1:
                        print("WARNING: Only one class in validation")
                        print(torch.unique(label))
                        continue

                    num_classes += 1
                    center_i, center_j = self.get_largest_cc_center(
                        foreground.cpu().numpy()
                    )
                    clicks = [(center_i, center_j)]

                    # Evaluate all clicks for validation
                    click_losses = []
                    click_losses_bce = []
                    click_losses_dice = []

                    for click_num in range(self.max_number_clicks):
                        logits = model(x, rgb, clicks)
                        dice_loss, bce_loss = self.loss_fn(
                            logits, label, tgt_class=int(cls)
                        )
                        combined_loss = 0.5 * dice_loss + 0.5 * bce_loss
                        sim = model.convert_to_sim(logits)

                        click_losses.append(combined_loss)
                        click_losses_bce.append(bce_loss)
                        click_losses_dice.append(dice_loss)

                        # Store metrics for first click only
                        if click_num == 0 and self.validation_metric_store:
                            self.validation_metric_store(sim, label, cls)

                        # Log validation figures
                        if self.logger and click_num == 0 and epoch % 5 == 0:
                            class_name = val_dataset.class_label_to_name(cls.item())
                            self._log_validation_figure(
                                rgb, sim, label_rgb, clicks, class_name, idx, click_num
                            )

                        # Compute next click
                        if click_num < self.max_number_clicks - 1:
                            clicks.append(
                                self.compute_next_pixel(sim, foreground, clicks)
                            )

                    # Average over clicks for this class
                    val_sample_loss += torch.stack(click_losses).mean().item()
                    val_sample_bce_loss += torch.stack(click_losses_bce).mean().item()
                    val_sample_dice_loss += torch.stack(click_losses_dice).mean().item()

                # Average over classes
                if num_classes > 0:
                    val_sample_loss /= num_classes
                    val_sample_bce_loss /= num_classes
                    val_sample_dice_loss /= num_classes

                val_running_loss += val_sample_loss
                val_running_bce_loss += val_sample_bce_loss
                val_running_dice_loss += val_sample_dice_loss

                # Log validation batch metrics
                if self.logger:
                    wandb.log(
                        {
                            "val_batch_loss": val_sample_loss,
                            "val_batch_bce_loss": val_sample_bce_loss,
                            "val_batch_dice_loss": val_sample_dice_loss,
                            "epoch": epoch,
                            "val_batch": idx,
                        }
                    )

                del x, label, rgb, label_rgb
                torch.cuda.empty_cache()

        # Compute and log validation metrics
        if self.validation_metric_store:
            self._log_validation_metrics()

        # Calculate averages
        num_samples = len(val_dataset)
        return (
            val_running_loss / num_samples,
            val_running_bce_loss / num_samples,
            val_running_dice_loss / num_samples,
        )

    def _get_predefined_click(self, label, cls, train=False):
        """Get predefined initial click for a class"""
        click_coords = self.random_labeled_pixel(label.cpu().numpy(), cls)
        return click_coords

    def _should_log_training_viz(self, epoch, idx, train_length):
        """Determine if we should log training visualization"""
        if not self.logger:
            return False

        if train_length <= 4:
            log_ratio = True
        else:
            log_ratio = (idx % (train_length // 2)) == 0

        return (epoch % (self.num_epochs // 2)) == 0 and log_ratio

    def _log_training_figure(
        self, rgb, sim, label_rgb, clicks, class_name, idx, click_num
    ):
        """Log training figure"""
        fig = create_similarity_figure(
            rgb, sim.detach().cpu().numpy(), label_rgb, clicks, title=str(idx)
        )
        wandb.log(
            {
                f"train_figs/{class_name}/{click_num + 1}_clicks/{idx}/Similarity Plot": wandb.Image(
                    fig
                )
            }
        )
        plt.close()

    def _log_validation_figure(
        self, rgb, sim, label_rgb, clicks, class_name, idx, click_num
    ):
        """Log validation figure"""
        fig = create_similarity_figure(
            rgb, sim.detach().cpu().numpy(), label_rgb, clicks, title=str(idx)
        )
        wandb.log(
            {
                f"val_figs/{class_name}/{click_num + 1}_clicks/{idx}/Similarity Plot": wandb.Image(
                    fig
                )
            }
        )
        plt.close()

    def _log_weights(self, model):
        pass  # for now don't need
        # """Log model weights"""
        # for name, param in model.named_parameters():
            # if param.requires_grad:
                # wandb.log({f"Weights/{name}": wandb.Histogram(param.data.cpu())})

        # if hasattr(self, "save_decoder_weights") and self.save_decoder_weights:
            # for name, param in model.sam_2.model.sam_mask_decoder.named_parameters():
                # if param.requires_grad:
                    # wandb.log({f"Weights/{name}": wandb.Histogram(param.data.cpu())})

    def _log_validation_metrics(self):
        """Log validation metrics"""
        overall_metrics = self.validation_metric_store.compute_overall()
        macro_metrics = defaultdict(list)

        # Collect metrics
        for cls in overall_metrics.keys():
            for metric_name, values in overall_metrics[cls].items():
                macro_metrics[metric_name].append(values["mean"])

        # Log macro metrics
        for metric_name, values in macro_metrics.items():
            wandb.log(
                {
                    f"validation_metric/1_click/macro/mean_{metric_name}": np.nanmean(
                        values
                    ),
                }
            )

    def fit_test(
        self,
        chosen_fold: int = None,
        from_pretrained: bool = False,
        test_only: bool = False,
        val_only: bool = False,
    ):
        fold_num_list = list(range(self.num_folds))
        for fold_num in fold_num_list:
            if chosen_fold and (fold_num != chosen_fold):
                continue
            print(f"Fold: {fold_num}")
            print("#" * 50)
            if self.logger:
                config = self.hparams.copy()
                config["fold"] = fold_num
                run_name = f"fold-{fold_num}"
                wandb.init(
                    project=settings.PROJECT_NAME,
                    group=self.hparams.get("GROUP_NAME"),
                    name=run_name,
                    job_type="fit",
                    config=config,
                )
            model = self.model_fn()
            if from_pretrained:
                # logic to load model here
                weight_path = self.hparams.get("weight_path", False)
                assert weight_path
                model.load_model_from_path(weight_path)
            if not test_only:
                optimizer, scheduler = model.get_optim_scheduler(
                    dataset=self.train_datasets[fold_num], epochs=self.num_epochs
                )
                model.to(self.device)
                best_model, best_val_loss = self.train(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    train_loader=self.train_loaders[fold_num],
                    val_dataset=self.val_datasets[fold_num],
                    fold_num=fold_num,
                    val_only=val_only,
                )
                best_model.to(self.device)
            else:
                best_model = model.to(self.device)
            self.test(model=best_model, test_dataset=self.test_datasets[fold_num])
            # reset metrics
            for metric_store in self.click_metric_stores:
                metric_store.reset()
            # test
            if self.logger:
                wandb.finish()


class PromptSAMFuseHeipor(PromptSAMFuseHib):
    def __init__(self, model_fn: Any, hparams: dict, logger: Any = None):
        self.model_fn = model_fn
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.hparams = hparams
        self.num_folds = 5
        # on device
        self.device = self.get_device()
        # logger
        self.logger = logger
        # optimization
        self.num_epochs = hparams.get("num_epochs")
        self.batch_size = hparams.get("batch_size")
        self.learning_rate_decoder = float(hparams.get("learning_rate_decoder", False))
        self.learning_rate_spectra = float(hparams.get("learning_rate_spectra", False))
        self.max_number_clicks = int(hparams.get("max_number_clicks", False))
        self.transform = choose_transforms(hparams.get("transform", None))
        self.model_name = self.hparams.get("model_name")
        if "finetune" in self.model_name:
            self.save_decoder_weights = True
        else:
            self.save_decoder_weights = False

    def prepare(self):
        # train datasets
        self.train_datasets = [
            HeiporDataset(fold_num=i, stage="train", transform=self.transform)
            for i in range(self.num_folds)
        ]
        self.train_loaders = [
            DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=no_collate,
                generator=torch.Generator().manual_seed(
                    self.seed + fold_idx
                ),  # for different shuffling
            )
            for fold_idx, train_dataset in enumerate(self.train_datasets)
        ]

        self.val_datasets = [
            HeiporDataset(
                fold_num=i,
                stage="val",
                transform=None,
            )
            for i in range(self.num_folds)
        ]
        self.test_datasets = [
            HeiporDataset(
                fold_num=i,
                stage="test",
                transform=None,
            )
            for i in range(self.num_folds)
        ]
        # metric stores
        self.validation_metric_store = MetricKeeper(
            classes=self.test_datasets[0].classes,
            ignore_classes=self.test_datasets[0].ignore_classes,
            partial=False,
        )
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=False,
            )
            for _ in range(self.max_number_clicks)
        ]
        self.loss_fn = FuseLoss()


class PromptSAMFuseSlimbrain(PromptSAMFuseHib):
    def __init__(self, model_fn: Any, hparams: dict, logger: Any = None):
        self.model_fn = model_fn
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.logger = logger
        self.hparams = hparams
        self.num_folds = 5
        self.json_path = self.hparams.get("json_path")
        self.json = utils.load_json(self.json_path)
        self.dataset_root = self.hparams.get("dataset_root")
        # on device
        self.device = self.get_device()
        # logger
        self.logger = logger
        # optimization
        self.num_epochs = hparams.get("num_epochs")
        self.batch_size = hparams.get("batch_size")
        self.learning_rate_decoder = float(hparams.get("learning_rate_decoder", False))
        self.learning_rate_spectra = float(hparams.get("learning_rate_spectra", False))
        self.max_number_clicks = int(hparams.get("max_number_clicks", False))
        self.transform = choose_transforms(hparams.get("transform", None))
        self.model_name = self.hparams.get("model_name")
        if "finetune" in self.model_name:
            self.save_decoder_weights = True
        else:
            self.save_decoder_weights = False
        
    def prepare(self):
        if self.hparams.get("dataset_name") == "slimbrain_headwall":
            dataset_fn = SlimbrainHeadwallLinescan
        elif self.hparams.get("dataset_name") == "slimbrain_ximea":
            dataset_fn = SlimbrainXimeaSnapshot
        else:
            raise NotImplementedError()

        self.train_datasets = [
            dataset_fn(
                dataset_root=self.dataset_root,
                folder_paths=self.json[str(i)],
                stage="train",
                transform=self.transform,
            )
            for i in range(self.num_folds)
        ]
        self.train_loaders = [
            DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=no_collate,
                generator=torch.Generator().manual_seed(
                    self.seed + fold_idx
                ),  # for different shuffling
            )
            for fold_idx, train_dataset in enumerate(self.train_datasets)
        ]

        self.val_datasets = [
            dataset_fn(
                dataset_root=self.dataset_root,
                folder_paths=self.json[str(i)],
                stage="val",
                transform=None,
            )
            for i in range(self.num_folds)
        ]

        self.test_datasets = [
            dataset_fn(
                dataset_root=self.dataset_root,
                folder_paths=self.json[str(i)],
                stage="test",
                transform=None,
            )
            for i in range(self.num_folds)
        ]
        self.validation_metric_store = MetricKeeper(
            classes=self.test_datasets[0].classes, partial=True
        )
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]
        self.loss_fn = FuseLoss(ignore_classes=self.val_datasets[0].ignore_classes)


if __name__ == "__main__":
    pass
