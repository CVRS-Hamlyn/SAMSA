from models import FinetuneSAM2, FinetuneSAM2HiRes
from trainers import PromptSAMFuseHib
import os
import utils
import wandb
import settings

"""
Custom script to run n-click training on the datasets with models....
"""


class NClickTrainer(PromptSAMFuseHib):
    def __init__(self, model_fn, hparams, logger=None):
        super().__init__(model_fn, hparams, logger)

    def fit_test(self, chosen_fold: int = None):
        for fold_num in range(self.num_folds):
            if chosen_fold and (fold_num != chosen_fold):
                continue
            print(f"Fold: {fold_num}")
            print("#" * 50)
            if self.logger:
                config = self.hparams.copy()
                config["fold"] = fold_num
                run_name = f"shot-fold-{fold_num}"
                wandb.init(
                    project=settings.PROJECT_NAME + "_n_click",
                    group=self.hparams.get("GROUP_NAME"),
                    name=run_name,
                    job_type="fit",
                    config=config,
                )
            best_model = self.model_fn()
            best_model.load_model_from_path(
                f"tmp/{best_model.__class__.__name__}-fold_{fold_num}.pt"
            )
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
        hparams["max_number_clicks"] = 20
        if hparams.get("logging"):
            hparams["GROUP_NAME"] = (
                f"{hparams.get('model_name')}:{wandb.util.generate_id()}"
            )
        utils.seed_everything(hparams.get("seed"))
        trainer = NClickTrainer(
            model_fn=model_fn, hparams=hparams, logger=hparams.get("logging")
        )
        print(hparams)
        # here we change the length of the train dataset to
        trainer.prepare()
        print("Running click training...")
        trainer.fit_test()


if __name__ == "__main__":
    main()
