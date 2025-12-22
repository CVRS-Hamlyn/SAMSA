from models import Sam2, FinetuneSAM2HiRes
from trainers import PromptSAMFuseHeipor
import os
import utils
import wandb
import settings
from main import trainable_models

"""
Custom script to run on heipor dataset with models....
"""


class HeiporTest(PromptSAMFuseHeipor):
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
                    project=settings.PROJECT_NAME + "_heipor",
                    group=self.hparams.get("GROUP_NAME"),
                    name=run_name,
                    job_type="fit",
                    config=config,
                )
            best_model = self.model_fn()
            if self.hparams.get("model_name") in trainable_models:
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


def run():
    for model_fn, model_name in zip(
        [Sam2, FinetuneSAM2HiRes], ["sam2", "finetune_sam2_hi_res"]
    ):
        # first thing we do is set the trainers and hparams
        hparams = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/hib.yaml")))
        hparams["max_number_clicks"] = 1
        if hparams.get("logging"):
            hparams["GROUP_NAME"] = (
                f"{hparams.get('model_name')}:{wandb.util.generate_id()}"
            )
        utils.seed_everything(hparams.get("seed"))
        trainer = HeiporTest(
            model_fn=model_fn, hparams=hparams, logger=hparams.get("logging")
        )
        print(hparams)
        trainer.prepare()
        print("Running click training...")
        trainer.fit_test()


if __name__ == "__main__":
    run()
