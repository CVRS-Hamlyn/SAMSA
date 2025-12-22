from abc import ABC
import copy
import gc
import settings
import os
import datetime
from typing import Any
import torch
import torch.optim as optim
import glob
import utils
import numpy as np
from tqdm import tqdm
from datasets import (
    BaseDataset,
    HibDataset,
    MsiDataset,
    MsiHibCombinedDataset,
    HeiporDataset
)
from torch.utils.data import DataLoader
# from htc import settings_atlas
import time
from metrics import (
    MetricKeeper,
    create_similarity_figure,
    plot_performance_curves
)
from models import BaseModel
import wandb
from skimage.measure import label   
import matplotlib.pyplot as plt
from collections import defaultdict
from loss_functions import FuseLoss
from transforms import choose_transforms


class BaseTrainer(ABC):
    def __init__(self, model: Any, hparams: dict, logger: Any=None):
        self.logger = logger

    def prepare(self): raise NotImplementedError()
    
    def fit(self): raise NotImplementedError()
    
    def test(self): raise NotImplementedError()
    
    def fit_test(self, chosen_fold: int = None, from_pretrained: bool = False, test_only: bool = False, val_only: bool = False): raise NotImplementedError()

    def get_device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"


class SpectralSpatialHib(BaseTrainer):
    def __init__(self, model: Any, hparams: dict, logger: Any=None):
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.model = model
        self.logger = logger
        self.hparams = hparams
        self.num_folds = 5
        self.fold_paths = [
            os.path.join(hparams.get("fold_path"), f"fold_{idx}.json") for idx in range(self.num_folds)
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
            return_label_rgb=True) for i in range(self.num_folds)
        ]

        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True
            ) for _ in range(self.max_number_clicks)
        ]

    def fit(self): pass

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
            center_y, center_x = int(y_indices[closest_idx]), int(x_indices[closest_idx])
    
        return [center_y, center_x]
    
    def random_labeled_pixel(self, label, cls):
        coords = np.argwhere(label == cls)
        if len(coords) == 0:
            return None
        random_idx = self.rng.choice(len(coords))
        return tuple(coords[random_idx])
    
    def compute_next_pixel(self, sim: torch.tensor, foreground: torch.tensor, clicks: list[tuple[int, int]]):
        # find the least similar pixel that belongs to the foreground class
        # can not be in clicks
        # Create click mask
        click_mask = torch.zeros_like(sim, dtype=torch.bool)
        for i, j in clicks:
            click_mask[i, j] = True

        # Mask out non-foreground pixels and existing clicks
        sim_masked = sim.clone()
        sim_masked[~foreground] = float('inf')
        sim_masked[click_mask] = float('inf')
   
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
            distances = (min_i - center_y).float() ** 2 + (min_j - center_x).float() ** 2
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
    
    def test(self, model: BaseModel, test_dataset: BaseDataset, test_name: str = "test"):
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

                for cls in torch.tensor(sorted(torch.unique(label).tolist()), device=label.device):
                    if cls in test_dataset.ignore_classes:
                        continue

                    foreground = (label == cls)
                    center_i, center_j = self.get_largest_cc_center(foreground.cpu().numpy())
                    clicks = [(center_i, center_j)]

                    for num_clicks in range(self.max_number_clicks):
                        t1 = time.time()
                        sim = model(x, rgb, clicks)
                        sim = model.convert_to_sim(sim)
                        time_stores[num_clicks].append(time.time()-t1)

                        computed_metrics = self.click_metric_stores[num_clicks](sim, label, cls)

                        if self.logger and (idx%(num_images//4) == 0):
                            class_name = test_dataset.class_label_to_name(cls.item())
                            fig = create_similarity_figure(rgb, sim.detach().cpu().numpy(), label_rgb, clicks, title=str(idx))
                            wandb.log({f'{test_name}_{class_name}/{num_clicks+1}_clicks/Similarity Plot': wandb.Image(fig)})
                            plt.close()

                            fig = plot_performance_curves(computed_metrics, title=str(idx))
                            wandb.log({f'{test_name}_{class_name}/{num_clicks+1}_clicks/Performance Curves': wandb.Image(fig)})
                            plt.close()

                            # here we want the last layer hi res features
                            if hasattr(model, 'get_feat_s0') and (num_clicks == 0):
                                feat_s0 = model.get_feat_s0()
                                # Check if feat_s0 exists and is a torch tensor with correct dimensions
                                if (
                                    feat_s0 is not None 
                                    and isinstance(feat_s0, torch.Tensor)
                                    and feat_s0.size() == torch.Size([1, 32, 256, 256])
                                ):
                                    # Create a grid of the 32 feature maps
                                    # Normalize features
                                    features_normalized = torch.nn.functional.normalize(feat_s0[0], dim=(1,2))
        
                                    # Create a figure with 4x8 grid of subplots
                                    fig, axes = plt.subplots(4, 8, figsize=(20, 10))
                                    fig.suptitle('High Resolution Feature Maps')
        
                                    # Plot each feature map
                                    for jdx, ax in enumerate(axes.flat):
                                        if jdx < 32:  # We have 32 feature maps
                                            # Get the feature map and convert to numpy
                                            feature_map = features_normalized[jdx].float().numpy()
                                            
                                            # Plot on the corresponding subplot
                                            im = ax.imshow(feature_map, cmap='gray')
                                            ax.axis('off')  # Remove axes
                                            ax.set_title(f'Feature {jdx+1}')
        
                                    # Adjust layout and add colorbar
                                    plt.tight_layout()
        
                                    # Log the figure to wandb
                                    wandb.log({
                                        f'{test_name}_{class_name}/hi_res_features': wandb.Image(fig),
                                        f'{test_name}_{class_name}/hi_res_features_shape': str(feat_s0.size())
                                    })
                                    # Clean up
                                    plt.close(fig)
                                else:
                                    print(f"Warning: feat_s0 shape incorrect or not a torch tensor. Shape: {feat_s0.size() if hasattr(feat_s0, 'size') else None}")
                        next_click = self.compute_next_pixel(sim, foreground, clicks)
                        if next_click is None:
                            print(f"No more pixels to click at click number {num_clicks}.")
                            break
                        clicks.append(next_click)

            if self.logger:
                # Log inference times
                for num_clicks, times in enumerate(time_stores):
                    wandb.log({f"{test_name}_inference_time/clicks_{num_clicks+1}": np.mean(times)})

                # Compute overall metrics
                self.click_store_overalls = [store.compute_overall() for store in self.click_metric_stores]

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
                            wandb.log({
                                f'{test_name}_metrics/metrics/{num_clicks+1}_clicks/{class_name}/mean_{metric_name}': values["mean"],
                                f'{test_name}_metrics/metrics/{num_clicks+1}_clicks/{class_name}/std_{metric_name}': values["std"]
                            })

                    # Log macro metrics once
                    for metric_name, values in macro_metrics.items():
                        wandb.log({
                            f'{test_name}_metrics/{num_clicks+1}_clicks/macro/mean_{metric_name}': np.nanmean(values),
                            f'{test_name}_metrics/{num_clicks+1}_clicks/macro/std_{metric_name}': np.nanstd(values)
                        })

                    # Add to metrics_by_clicks for plotting
                    for metric_name, values in macro_metrics.items():
                        metrics_by_clicks[metric_name]['values'].append(np.nanmean(values))
                        metrics_by_clicks[metric_name]['clicks'].append(num_clicks + 1)

                # Create line plots using wandb.Table
                for metric_name, data in metrics_by_clicks.items():
                   table_data = [[x, y] for (x, y) in zip(data['clicks'], data['values'])]
                   table = wandb.Table(data=table_data, columns=["clicks", "value"])
                   wandb.log({
                       f'{test_name}_plots/macro_{metric_name}_vs_clicks': wandb.plot.line(
                           table, "clicks", "value", title=f"{metric_name} vs Number of Clicks"
                       )
                   })

    def fit_test(self, chosen_fold: int = None, from_pretrained: bool = False, test_only: bool = False, val_only: bool = False):
        for fold_num in range(self.num_folds):
            if chosen_fold and (fold_num != chosen_fold):
                continue
            print(f"Fold: {fold_num}")
            print("#"*50)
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
    def __init__(self, model: Any, hparams: dict, logger: Any=None):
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
            MsiDataset(self.fold_paths[f"fold_{i}"], stage="test", transform=self.transform) for i in range(self.num_folds)
        ]
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True
            ) for _ in range(self.max_number_clicks)
        ]


class SpectralSpatialHeipor(SpectralSpatialHib):
    def __init__(self, model: Any, hparams: dict, logger: Any=None):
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
            ) for i in range(self.num_folds)

        ]
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=False
            ) for _ in range(self.max_number_clicks)
        ]


def no_collate(batch):
            assert len(batch) == 1, "Batch size must be 1"
            return batch[0]


class PromptSAMFuseHib(SpectralSpatialHib):
    def __init__(self, model_fn: Any, hparams: dict, logger: Any=None):
        self.model_fn = model_fn
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.hparams = hparams
        self.num_folds = 5 
        self.fold_paths = [
            os.path.join(hparams.get("fold_path"), f"fold_{idx}.json") for idx in range(self.num_folds)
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
            return_label_rgb=True) for i in range(self.num_folds)
        ]
        self.train_loaders = [
            DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=no_collate,
                generator=torch.Generator().manual_seed(self.seed + fold_idx)  # for different shuffling
            ) for fold_idx, train_dataset in enumerate(self.train_datasets)]

        self.val_datasets = [
            HibDataset(
            json_path=self.fold_paths[i],
            stage="validation",
            transform=None,
            return_rgb=True,
            return_label_rgb=True) for i in range(self.num_folds)
        ]
        self.test_datasets = [
            HibDataset(
            json_path=self.fold_paths[i],
            stage="test",
            transform=None,
            return_rgb=True,
            return_label_rgb=True) for i in range(self.num_folds)

        ]
        self.validation_metric_store = MetricKeeper(
                classes=self.test_datasets[0].classes,
                partial=False)
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True
            ) for _ in range(self.max_number_clicks)
        ]
        self.loss_fn = FuseLoss(ignore_classes=self.val_datasets[0].ignore_classes)
    
    def train(self, model: BaseModel, optimizer: optim, scheduler: optim.lr_scheduler, train_loader: DataLoader, val_dataset: BaseDataset, fold_num: int, val_only: bool = False, save_models: bool = True):
        if self.logger:
            # Log hyperparameters
            wandb.config.update({
                "num_epochs": self.num_epochs,
                "max_clicks": self.max_number_clicks
            })
        best_val_loss = float('inf')
        # Loss Functions
        for epoch in range(self.num_epochs):
            if not val_only:
                model.train()
                running_loss = 0.0
                running_bce_loss = 0.0
                running_dice_loss = 0.0
                train_length = len(train_loader.dataset)
                # train epoch
                for idx, sample in enumerate(tqdm(train_loader, desc=f"Training: epoch {epoch + 1}/{self.num_epochs}")):
                    # batch_size should be one
                    x, label, rgb, label_rgb = self.unpack_dataset(sample)
                    x, label = x.to(self.device), label.to(self.device)

                    optimizer.zero_grad()  # Reset gradients
                    total_loss = 0.0  # Aggregate loss over clicks and classes
                    total_bce_loss = 0.0
                    total_dice_loss = 0.0

                    for cls in torch.tensor(sorted(torch.unique(label).tolist()), device=label.device):
                        if cls in val_dataset.ignore_classes:
                            continue
                        foreground = (label == cls)

                        # choose point to click on 80% random, 20% largest CC
                        if self.rng.random() < 0.8:
                            click_coords = self.random_labeled_pixel(label.cpu().numpy(), cls.cpu().numpy())
                            if click_coords is None:  # Fallback if no pixels found
                                click_coords = self.get_largest_cc_center((label == cls).cpu().numpy())
                        else:
                            click_coords = self.get_largest_cc_center((label == cls).cpu().numpy())
                        clicks = [click_coords]
                        click_losses = []  # Store click-wise losses
                        click_losses_bce = []
                        click_losses_dice = []
                        for click_num in range(self.max_number_clicks):
                            logits = model(x, rgb, clicks)
                            sim = model.convert_to_sim(logits)
                            # loss here
                            dice_loss, bce_loss = self.loss_fn(logits, label, tgt_class=int(cls))
                            combined_loss = 0.5 * dice_loss + 0.5 * bce_loss
                            click_losses.append(combined_loss)
                            click_losses_bce.append(bce_loss)
                            click_losses_dice.append(dice_loss)
                            if self.logger:
                                # Log individual click losses
                                wandb.log({
                                    f"train_click_{click_num}_loss": combined_loss.item(),
                                    "epoch": epoch,
                                    "batch": idx
                                })
                            
                            if train_length <= 4:
                                log_ratio = True
                            else:
                                log_ratio = ((idx % (train_length // 4 )) == 0)
                            if self.logger and (click_num == 0) and ((epoch % (self.num_epochs//2)) == 0) and log_ratio:
                                class_name = val_dataset.class_label_to_name(cls.item())
                                fig = create_similarity_figure(rgb, sim.detach().cpu().numpy(), label_rgb, clicks, title=str(idx))
                                wandb.log({f'train_figs/{class_name}/{click_num+1}_clicks/{idx}/Similarity Plot': wandb.Image(fig)})
                                plt.close()
                            # compute next click
                            clicks.append(self.compute_next_pixel(sim, foreground, clicks))

                         # Aggregate click-wise loss
                        total_loss += torch.stack(click_losses).mean()
                        total_bce_loss += torch.stack(click_losses_bce).mean()
                        total_dice_loss += torch.stack(click_losses_dice).mean()

                    # Backward Propagation
                    total_loss.backward()
                    optimizer.step()
                    scheduler.step()
                    running_loss += total_loss.item()
                    running_bce_loss += total_bce_loss.item()
                    running_dice_loss += total_dice_loss.item()

                    if self.logger:
                        # Log batch metrics
                        wandb.log({
                            "train_batch_loss": total_loss.item(),
                            "train_batch_bce_loss": total_bce_loss.item(),
                            "train_batch_dice_loss": total_dice_loss.item(),
                            "learning_rate": scheduler.get_last_lr()[0],
                            "epoch": epoch,
                            "batch": idx
                        })
                        # Log weights after optimizer step
                        for name, param in model.named_parameters():
                            if param.requires_grad:
                                wandb.log({f"Weights/{name}": wandb.Histogram(param.data.cpu())})
                        if self.save_decoder_weights:
                            for name, param in model.sam_2.model.sam_mask_decoder.named_parameters():
                                if param.requires_grad:
                                    wandb.log({f"Weights/{name}": wandb.Histogram(param.data.cpu())})

                    # remove info from device
                    del x, label, rgb, label_rgb
                    torch.cuda.empty_cache()
            
                avg_train_loss = running_loss / len(train_loader.dataset)
                avg_train_bce_loss = running_bce_loss / len(train_loader.dataset)
                avg_train_dice_loss = running_dice_loss / len(train_loader.dataset)
            
            # Validation Phase
            model.eval()
            if self.validation_metric_store:
                self.validation_metric_store.reset()
            val_running_loss = 0.0
            val_running_bce_loss = 0.0
            val_running_dice_loss = 0.0
            with torch.no_grad():
                for idx, sample in enumerate(tqdm(val_dataset, desc=f"Validation: epoch {epoch + 1}/{self.num_epochs}")):
                    x, label, rgb, label_rgb = self.unpack_dataset(sample)
                    x, label = x.to(self.device), label.to(self.device)
                    
                    val_total_loss = 0.0
                    val_total_bce_loss = 0.0
                    val_total_dice_loss = 0.0
                    for cls in torch.tensor(sorted(torch.unique(label).tolist()), device=label.device):
                        if cls in val_dataset.ignore_classes:
                            continue
                        foreground = (label == cls)
                        if len(torch.unique(foreground))==1:
                            print("WARNING: Only one class in validation")
                            print(torch.unique(label))
                            continue


                        center_i, center_j = self.get_largest_cc_center(foreground.cpu().numpy())
                        clicks = [(center_i, center_j)]
                        
                        click_losses = []
                        click_losses_bce = []
                        click_losses_dice = [] 
                        for click_num in range(self.max_number_clicks):
                            logits = model(x, rgb, clicks)
                            dice_loss, bce_loss = self.loss_fn(logits, label, tgt_class=int(cls))
                            combined_loss = 0.5 * dice_loss + 0.5 * bce_loss
                            sim = model.convert_to_sim(logits)
                            click_losses.append(combined_loss)
                            click_losses_bce.append(bce_loss)
                            click_losses_dice.append(dice_loss)
                            # only store for click_num 0, for best model
                            if click_num == 0:
                                if self.validation_metric_store:
                                    self.validation_metric_store(sim, label, cls)
                            
                            if self.logger:
                                # Log validation click losses
                                wandb.log({
                                    f"val_click_{click_num+1}_loss": combined_loss.item(),
                                    "epoch": epoch,
                                    "val_batch": idx
                                })
                            
                            if self.logger and (click_num == 0) and epoch % 5 == 0:
                                class_name = val_dataset.class_label_to_name(cls.item())
                                fig = create_similarity_figure(rgb, sim.detach().cpu().numpy(), label_rgb, clicks, title=str(idx))
                                wandb.log({f'val_figs/{class_name}/{click_num+1}_clicks/{idx}/Similarity Plot': wandb.Image(fig)})
                                plt.close()

                            if self.logger:
                                wandb.log({
                                    "epoch": epoch,
                                    "val_batch": idx
                                })
                            
                            clicks.append(self.compute_next_pixel(sim, foreground, clicks))
                        
                        val_total_loss += torch.stack(click_losses).mean()
                        val_total_bce_loss += torch.stack(click_losses_bce).mean()
                        val_total_dice_loss += torch.stack(click_losses_dice).mean()
                    
                    val_running_loss += val_total_loss.item()
                    val_running_bce_loss += val_total_bce_loss.item()
                    val_running_dice_loss += val_total_dice_loss.item()
                    if self.logger:
                        # Log validation batch metrics
                        wandb.log({
                            "val_batch_loss": val_total_loss.item(),
                            "val_batch_bce_loss": val_total_bce_loss.item(),
                            "val_batch_dice_loss": val_total_dice_loss.item(),
                            "epoch": epoch,
                            "val_batch": idx
                        })
                    
                    del x, label, rgb, label_rgb
                    torch.cuda.empty_cache()
            
            avg_val_loss = val_running_loss / len(val_dataset)
            avg_val_bce_loss = val_running_bce_loss / len(val_dataset)
            avg_val_dice_loss = val_running_dice_loss / len(val_dataset)
            if self.validation_metric_store:
                overall_metrics = self.validation_metric_store.compute_overall() 
                macro_metrics = defaultdict(list)
                # Collect metrics
                for cls in overall_metrics.keys():
                    class_name = val_dataset.class_label_to_name(cls)
                    for metric_name, values in overall_metrics[cls].items():
                        macro_metrics[metric_name].append(values["mean"])

            # Log epoch metrics
            if self.logger:
                # Log macro metrics once
                if self.validation_metric_store:
                    for metric_name, values in macro_metrics.items():
                        wandb.log({
                            f'validation_metric/1_click/macro/mean_{metric_name}': np.nanmean(values),
                        })

                wandb.log({
                    "epoch": epoch,
                    "train_epoch_loss": avg_train_loss,
                    "train_epoch_bce_loss": avg_train_bce_loss,
                    "train_epoch_dice_loss": avg_train_dice_loss,
                    "val_epoch_loss": avg_val_loss,
                    "val_epoch_bce_loss": avg_val_bce_loss,
                    "val_epoch_dice_loss": avg_val_dice_loss,
                })
            
            # Save best model
            if (avg_val_loss < best_val_loss):
                best_val_loss = avg_val_loss
                best_model = copy.deepcopy(model).cpu()
                if save_models:
                    model.save_model(best_val_loss, fold_num, self.hparams.get("dataset_name"), self.logger, dir=self.hparams.get("save_dir", "tmp"))
        
        model.cpu()
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        return best_model, best_val_loss
    
    def fit_test(self, chosen_fold: int = None, from_pretrained: bool = False, test_only: bool = False, val_only: bool = False):
        fold_num_list = list(range(self.num_folds))
        for fold_num in fold_num_list:
            if chosen_fold and (fold_num != chosen_fold):
                continue
            print(f"Fold: {fold_num}")
            print("#"*50)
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
                optimizer, scheduler = model.get_optim_scheduler(dataset=self.train_datasets[fold_num], epochs=self.num_epochs)
                model.to(self.device)
                best_model, best_val_loss = self.train(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    train_loader=self.train_loaders[fold_num],
                    val_dataset=self.val_datasets[fold_num],
                    fold_num=fold_num,
                    val_only=val_only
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
    
class PromptSAMFuseMsi(PromptSAMFuseHib):
    def __init__(self, model_fn: Any, hparams: dict, logger: Any=None):
        super().__init__(model_fn=model_fn, hparams=hparams, logger=logger)
        self.fold_paths = utils.load_json(hparams.get("fold_path"))
    
    def prepare(self):
        # train dataset and loader
        self.train_datasets = [
            MsiDataset(
                paths=self.fold_paths[f"fold_{i}"],
                stage="train",
                transform=self.transform
            ) for i in range(self.num_folds)
        ]
        self.train_loaders = [
            DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=no_collate,
                generator=torch.Generator().manual_seed(self.seed + fold_idx)  # for different shuffling
            ) for fold_idx, train_dataset in enumerate(self.train_datasets)]
        # val
        self.val_datasets = [
            MsiDataset(self.fold_paths[f"fold_{i}"], stage="val", transform=self.transform) for i in range(self.num_folds)
        ]
        # test datasets
        self.test_datasets = [
            MsiDataset(self.fold_paths[f"fold_{i}"], stage="test", transform=self.transform) for i in range(self.num_folds)
        ]
        # metric stores
        self.validation_metric_store = MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True)
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=True
            ) for _ in range(self.max_number_clicks)
        ]
        self.loss_fn = FuseLoss(self.val_datasets[0].ignore_classes)


class PromptSAMFuseHeipor(PromptSAMFuseHib):
    def __init__(self, model_fn: Any, hparams: dict, logger: Any=None):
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
            HeiporDataset(
                fold_num=i,
                stage="train",
                transform=self.transform
            ) for i in range(self.num_folds)
        ]
        self.train_loaders = [
            DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=no_collate,
                generator=torch.Generator().manual_seed(self.seed + fold_idx)  # for different shuffling
            ) for fold_idx, train_dataset in enumerate(self.train_datasets)]
        
        self.val_datasets = [
            HeiporDataset(
                fold_num=i,
                stage="val",
                transform=None,
            ) for i in range(self.num_folds)
        ]
        self.test_datasets = [
            HeiporDataset(
                fold_num=i,
                stage="test",
                transform=None,
            ) for i in range(self.num_folds)
        ]
        # metric stores
        self.validation_metric_store = MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=False)
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.test_datasets[0].classes,
                ignore_classes=self.test_datasets[0].ignore_classes,
                partial=False
            ) for _ in range(self.max_number_clicks)
        ]
        self.loss_fn = FuseLoss()


if __name__ == "__main__":
    pass