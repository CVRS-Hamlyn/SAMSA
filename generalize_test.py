from models import (
    FinetuneSAM2NoTumour,
    FinetuneSAM2HiResNoTumour
)
from trainers import PromptSAMFuseHib
import os
import torch.optim as optim
import utils
import torch
from collections import defaultdict
import copy
import numpy as np
from torch.utils.data import DataLoader
import wandb
from datasets import BaseDataset
from models import BaseModel
from tqdm import tqdm
import gc
from metrics import (
    create_similarity_figure,
)
import matplotlib.pyplot as plt
"""
Custom script to run n-shot training on the datasets with models....
"""

class GeneralizeTrainer(PromptSAMFuseHib):
    def __init__(self, model_fn, hparams, logger = None):
        super().__init__(model_fn, hparams, logger)
    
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
                        if cls.item() == 2:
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


def run():
    for model_fn, model_name in zip([FinetuneSAM2NoTumour, FinetuneSAM2HiResNoTumour], ["finetune_sam2_no_tumour", "finetune_sam2_hi_res_no_tumour"]):
        # first thing we do is set the trainers and hparams
        hparams = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/hib.yaml")))
        hparams["max_number_clicks"] = 1
        if hparams.get("logging"):
            hparams["GROUP_NAME"] = (f"{hparams.get('model_name')}:{wandb.util.generate_id()}")
        utils.seed_everything(hparams.get("seed"))
        trainer = GeneralizeTrainer(model_fn=model_fn, hparams=hparams, logger=hparams.get("logging"))
        print(hparams)
        # here we change the length of the train dataset to
        trainer.prepare()
        print("Running click training...") 
        trainer.fit_test()


if __name__ == "__main__":
    run()