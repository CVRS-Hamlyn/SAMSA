from models import FinetuneSAM2, FinetuneSAM2HiRes
from trainers import PromptSAMFuseHib, no_collate
import os
import utils
import wandb
from loss_functions import FuseLoss
import torch
from datasets import HeiporDataset, HibDataset
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset
from metrics import MetricKeeper
os.environ["PATH_Tivita_HeiPorSPECTRAL"] = "/home/tay/Documents/datasets/HeiPorSPECTRAL"
import bisect
import settings
"""
Custom script to run on heipor dataset with models....

commit: 4e7be71
"""

# class HibHeiporMixedDataset(DatasetImage, BaseDataset):
#     def __init__(self, hib_json_path, heipor_fold_num, stage="train", transform=None):
#         self.stage = stage
#         self.transform = transform
#         self.hib_json_path = hib_json_path
#         self.heipor_fold_num = heipor_fold_num

#         # heipor
#         self.heipor_classes = settings_atlas.label_mapping.label_indices()
#         self.heipor_classes.append(100)
#         # we then must add 100 to all numbers, to add bias labels
#         self.heipor_classes = [x+100 for x in self.heipor_classes]
#         self.heipor_ignore_classses = [200]  # 100+100
#         # load fold
#         heipor_folds = utils.load_json("heipor/pigs_5folds.json")
#         self.heipor_fold = heipor_folds[heipor_fold_num]
#         # choose paths from stage
#         if self.stage == "train":
#             heipor_paths = [DataPath.from_image_name(x) for x in self.heipor_fold["train"]["image_names"]]
#         elif self.stage == "val":
#             heipor_paths = [DataPath.from_image_name(x) for x in self.heipor_fold["val"]["image_names"]]
#         elif self.stage == "test":
#             heipor_paths = [DataPath.from_image_name(x) for x in self.heipor_fold["test"]["image_names"]]
#         self.heipor_data_config = Config({
#             "input/n_channels": 100,
#             "input/preprocessing": "L1",
#             "input/annotation_name": ["polygon#annotator1", "polygon#annotator2", "polygon#annotator3"], 
#             "input/merge_annotations": "union",
#             "label_mapping": settings_atlas.label_mapping,
#         })
#         super().__init__(heipor_paths, train=train, config=self.data_config)


class MappedConcatDataset(ConcatDataset):
    def __init__(self, hib_dataset, heipor_dataset):
        self.hib_dataset = hib_dataset
        self.heipor_dataset = heipor_dataset
        self.datasets = [self.hib_dataset, self.heipor_dataset]
        super().__init__(self.datasets)

        # hib
        self.hib_classes = hib_dataset.classes
        self.hib_ignore_classes = hib_dataset.ignore_classes

        # heipor
        self.heipor_classes = [x+100 for x in heipor_dataset.classes]
        self.heipor_ignore_classes = [x+100 for x in heipor_dataset.ignore_classes]
        self.heipor_remap_fn = lambda x: x + 100
        self.heipor_remap_fn_inv = lambda x: x - 100

        self.classes = self.hib_classes + self.heipor_classes
        self.ignore_classes = self.hib_ignore_classes + self.heipor_ignore_classes
        self.num_classes = len(self.classes)
    
    def __getitem__(self, index):
        if index < 0:
            if -index > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            index = len(self) + index

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, index)
        if dataset_idx == 0:
            sample_idx = index
        else:
            sample_idx = index - self.cumulative_sizes[dataset_idx - 1]
    
        data, label = self.datasets[dataset_idx][sample_idx]
    
        if dataset_idx == 1:  # If sample is from the heipor_dataset
            label["label"] = self.heipor_remap_fn(label["label"])
            label["source"] = "heipor"
        else:
            label["source"] = "hib"
        return data, label
    
    def class_label_to_name(self, idx: int):
        if idx > 99:
            return self.heipor_dataset.class_label_to_name(self.heipor_remap_fn_inv(idx))
        else:
            return self.hib_dataset.class_label_to_name(idx)
    
    def class_label_to_color(self, idx: int):
        if idx > 99:
            return self.heipor_dataset.class_label_to_color(self.heipor_remap_fn_inv(idx))
        else:
            return self.hib_dataset.class_label_to_color(idx)
    
    
class MixedPromptTrainer(PromptSAMFuseHib):
    def __init__(self, model_fn, hparams, logger = None):
        super().__init__(model_fn, hparams, logger)

    def prepare(self):
        self.chosen_fold = self.hparams.get("chosen_fold", False)
        assert self.chosen_fold is not None
        # create train hib
        hib_train_dataset = HibDataset(
            json_path=self.fold_paths[self.chosen_fold],
            stage="train",
            transform=self.transform,
            return_rgb=True,
            return_label_rgb=True)

        # create train heipor
        heipor_train_dataset = HeiporDataset(
            fold_num=self.chosen_fold,
            stage="train",
            transform=self.transform
            )
        self.train_dataset = MappedConcatDataset(hib_dataset=hib_train_dataset, heipor_dataset=heipor_train_dataset)

        # create train loader
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=True,
            collate_fn=no_collate,
            generator=torch.Generator().manual_seed(self.seed))
        
        # val dataset
        hib_val_dataset = HibDataset(
            json_path=self.fold_paths[self.chosen_fold],
            stage="validation",
            transform=None,
            return_rgb=True,
            return_label_rgb=True)
        
        heipor_val_dataset = HeiporDataset(
            fold_num=self.chosen_fold,
            stage="val",
            transform=None
            )
        self.val_dataset = MappedConcatDataset(hib_dataset=hib_val_dataset, heipor_dataset=heipor_val_dataset)

        # test dataset
        self.hib_test_dataset = HibDataset(
            json_path=self.fold_paths[self.chosen_fold],
            stage="test",
            transform=None,
            return_rgb=True,
            return_label_rgb=True)
        
        self.heipor_test_dataset = HeiporDataset(
            fold_num=self.chosen_fold,
            stage="test",
            transform=None
            )
        self.loss_fn = FuseLoss(ignore_classes=self.hib_test_dataset.ignore_classes)

        # no validation metrics just keep loss....keep here anyway for placeholder
        self.validation_metric_store = None 
        # for test we have two seperate click stores we can set these up later...

    def fit_test(self):
        assert self.chosen_fold is not None
        print(f"Fold: {self.chosen_fold}")
        print("#"*50)
        if self.logger:
            config = self.hparams.copy()
            config["fold"] = self.chosen_fold
            run_name = f"fold-{self.chosen_fold}"
            wandb.init(
                project=settings.PROJECT_NAME+"_mixed_hib_heipor",
                group=self.hparams.get("GROUP_NAME"),
                name=run_name,
                job_type="fit",
                config=config,
            )
        model = self.model_fn()
        optimizer, scheduler = model.get_optim_scheduler(dataset=self.train_dataset, epochs=self.num_epochs)
        model.to(self.device)
        best_model, best_val_loss = self.train(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=self.train_loader,
            val_dataset=self.val_dataset,
            fold_num=self.chosen_fold,
            val_only=False
        )
        best_model.to(self.device)

        # here we test on each dataset individually
        # test hib
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.hib_test_dataset.classes,
                ignore_classes=self.hib_test_dataset.ignore_classes,
                partial=True
            ) for _ in range(self.max_number_clicks)
        ]
        self.test(model=best_model, test_dataset=self.hib_test_dataset, test_name="hib_test")
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.heipor_test_dataset.classes,
                ignore_classes=self.heipor_test_dataset.ignore_classes,
                partial=False
            ) for _ in range(self.max_number_clicks)
        ]
        # test heipor
        self.test(model=best_model, test_dataset=self.heipor_test_dataset, test_name="heipor_test")
        if self.logger:
                wandb.finish()



def run():
    for model_fn, model_name in zip([FinetuneSAM2, FinetuneSAM2HiRes], ["finetune_sam2", "finetune_sam2_hi_res"]):
        # first thing we do is set the trainers and hparams
        hparams_hib = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/hib.yaml")))
        hparams_heipor = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/heipor.yaml")))
        assert hparams_heipor.get("model_name") == hparams_hib.get("model_name")

        # create mixed hparams
        mixed_hparams = hparams_heipor.copy()
        mixed_hparams["fold_path"] = hparams_hib["fold_path"]
        utils.seed_everything(hparams_heipor.get("seed"))

        if mixed_hparams.get("logging"):
            mixed_hparams["GROUP_NAME"] = (f"{mixed_hparams.get('model_name')}:{wandb.util.generate_id()}")
        
        # set hparams
        mixed_hparams["chosen_fold"] = 4
        mixed_hparams["dataset_name"] = "mix"
        mixed_hparams["num_epochs"] = 20
        print(mixed_hparams)

        trainer = MixedPromptTrainer(model_fn=model_fn, hparams=mixed_hparams, logger=mixed_hparams.get("logging"))
        trainer.prepare()
        print("Running experiment")
        trainer.fit_test()


if __name__ == "__main__":
    run()