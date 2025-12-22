from models import FinetuneSAM2, FinetuneSAM2HiRes
from trainers import PromptSAMFuseHib, no_collate
import os
import utils
import torch
from torch.utils.data import DataLoader
import wandb
import settings

"""
Custom script to run n-shot training on the datasets with models....
"""


class NShotTrainer(PromptSAMFuseHib):
    def __init__(self, model_fn, hparams, logger=None):
        super().__init__(model_fn, hparams, logger)

    def fit_test(self, shot_n: int, chosen_fold: int = None):
        for fold_num in range(self.num_folds):
            if chosen_fold and (fold_num != chosen_fold):
                continue
            print(f"Fold: {fold_num}")
            print("#" * 50)
            if self.logger:
                config = self.hparams.copy()
                config["fold"] = fold_num
                config["shot_n"] = shot_n
                run_name = f"shot-{shot_n}-fold-{fold_num}"
                wandb.init(
                    project=settings.PROJECT_NAME + "_n_shot",
                    group=self.hparams.get("GROUP_NAME"),
                    name=run_name,
                    job_type="fit",
                    config=config,
                )
            model = self.model_fn()
            optimizer, scheduler = model.get_optim_scheduler(
                dataset=self.train_datasets[fold_num], epochs=self.num_epochs
            )
            model.to(self.device)
            best_model, _ = self.train(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_loader=self.train_loaders[fold_num],
                val_dataset=self.val_datasets[fold_num],
                fold_num=fold_num,
                save_models=False,
            )
            best_model.to(self.device)
            self.test(model=best_model, test_dataset=self.test_datasets[fold_num])
            # reset metrics
            for metric_store in self.click_metric_stores:
                metric_store.reset()
            # test
            if self.logger:
                wandb.finish()


def main():
    for model_fn, model_name in zip(
        [FinetuneSAM2, FinetuneSAM2HiRes], ["finetune_sam2", "finetune_sam2_hi_res"]
    ):
        # first thing we do is set the trainers and hparams
        hparams = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/hib.yaml")))
        if hparams.get("logging"):
            hparams["GROUP_NAME"] = (
                f"{hparams.get('model_name')}:{wandb.util.generate_id()}"
            )
        utils.seed_everything(hparams.get("seed"))
        trainer = NShotTrainer(
            model_fn=model_fn, hparams=hparams, logger=hparams.get("logging")
        )
        print(hparams)

        # here we change the length of the train dataset to
        for shot_n in [1, 3, 5, 10, 20]:
            trainer.prepare()
            print(f"Running {shot_n}-shot training...")
            # Select a random subset of `shot_n` samples from the training dataset
            for ddx in range(len(trainer.train_datasets)):
                full_train_dataset = trainer.train_datasets[ddx]
                selected_indices = torch.randperm(len(full_train_dataset))[
                    :shot_n
                ].tolist()
                trainer.train_datasets[ddx] = torch.utils.data.Subset(
                    full_train_dataset, selected_indices
                )
                if shot_n > len(full_train_dataset):
                    print(
                        f"Requested shot_n ({shot_n}) is greater than available samples ({len(full_train_dataset)}). Using full dataset."
                    )
                    shot_n = len(full_train_dataset)
                    # Create a new DataLoader for the reduced dataset
                trainer.train_loaders[ddx] = DataLoader(
                    trainer.train_datasets[ddx],
                    batch_size=1,
                    shuffle=True,
                    collate_fn=no_collate,
                    generator=torch.Generator().manual_seed(trainer.seed + ddx),
                )
            # set up trainer to have n_samples in dataset
            trainer.fit_test(shot_n=shot_n)


if __name__ == "__main__":
    main()
