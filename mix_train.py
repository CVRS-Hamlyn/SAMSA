import argparse
import bisect
import os

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

import settings
import utils
import wandb
from datasets import HeiporDataset, HibDataset, SlimbrainHeadwallLinescan, SlimbrainXimeaSnapshot
from loss_functions import FuseLoss
from metrics import MetricKeeper
from models import (
    FinetuneSam2_base,
    FinetuneSam2_large,
    FinetuneSam2_small,
    FinetuneSam2_tiny,
    SAMSAPrompted_base,
    SAMSAPrompted_large,
    SAMSAPrompted_large_mask,
    SAMSAPrompted_small,
    SAMSAPrompted_tiny,
)
from trainers import PromptSAMFuseHib, no_collate
from transforms import choose_transforms

os.environ["PATH_Tivita_HeiPorSPECTRAL"] = "/media/tay/alfie_hdd/datasets/HeiPorSPECTRAL"

"""
Custom script to run on all datasets...
"""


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
        self.heipor_classes = [x + 100 for x in heipor_dataset.classes]
        self.heipor_ignore_classes = [x + 100 for x in heipor_dataset.ignore_classes]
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


class MappedMultiConcatDataset(ConcatDataset):
    def __init__(self, hib_dataset, heipor_dataset, slimbrain_ximea_dataset, slimbrain_headwall_dataset):
        self.hib_dataset = hib_dataset
        self.heipor_dataset = heipor_dataset
        self.slimbrain_ximea_dataset = slimbrain_ximea_dataset
        self.slimbrain_headwall_dataset = slimbrain_headwall_dataset
        self.datasets = [self.hib_dataset, self.heipor_dataset, self.slimbrain_ximea_dataset, self.slimbrain_headwall_dataset]
        super().__init__(self.datasets)

        # Offsets for label remapping per dataset (single source of truth)
        self.offsets = {
            "hib": 0,
            "heipor": 100,
            "slimbrain_ximea": 500,
            "slimbrain_headwall": 1000,
        }

        # hib
        self.hib_classes = hib_dataset.classes
        self.hib_ignore_classes = hib_dataset.ignore_classes

        # heipor (uses offset)
        _off_h = self.offsets["heipor"]
        self.heipor_classes = [x + _off_h for x in heipor_dataset.classes]
        self.heipor_ignore_classes = [x + _off_h for x in heipor_dataset.ignore_classes]
        self.heipor_remap_fn = lambda x, _o=_off_h: x + _o
        self.heipor_remap_fn_inv = lambda x, _o=_off_h: x - _o

        # slimbrain_ximea (uses offset)
        _off_x = self.offsets["slimbrain_ximea"]
        self.slimbrain_ximea_classes = [x + _off_x for x in slimbrain_ximea_dataset.classes]
        self.slimbrain_ximea_ignore_classes = [x + _off_x for x in slimbrain_ximea_dataset.ignore_classes]
        self.slimbrain_ximea_remap_fn = lambda x, _o=_off_x: x + _o
        self.slimbrain_ximea_remap_fn_inv = lambda x, _o=_off_x: x - _o

        # slimbrain_headwall (uses offset)
        _off_hw = self.offsets["slimbrain_headwall"]
        self.slimbrain_headwall_classes = [x + _off_hw for x in slimbrain_headwall_dataset.classes]
        self.slimbrain_headwall_ignore_classes = [x + _off_hw for x in slimbrain_headwall_dataset.ignore_classes]
        self.slimbrain_headwall_remap_fn = lambda x, _o=_off_hw: x + _o
        self.slimbrain_headwall_remap_fn_inv = lambda x, _o=_off_hw: x - _o

        self.classes = self.hib_classes + self.heipor_classes + self.slimbrain_ximea_classes + self.slimbrain_headwall_classes
        self.ignore_classes = (
            self.hib_ignore_classes + self.heipor_ignore_classes + self.slimbrain_ximea_ignore_classes + self.slimbrain_headwall_ignore_classes
        )
        self.num_classes = len(self.classes)

    def _source_for_idx(self, idx: int):
        """Return (source_key, inv_remap_fn) for a global class index."""
        off = self.offsets
        if idx >= off["slimbrain_headwall"]:
            return "slimbrain_headwall", self.slimbrain_headwall_remap_fn_inv
        elif idx >= off["slimbrain_ximea"]:
            return "slimbrain_ximea", self.slimbrain_ximea_remap_fn_inv
        elif idx >= off["heipor"]:
            return "heipor", self.heipor_remap_fn_inv
        else:
            return "hib", None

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

        if dataset_idx == 1:  # heipor
            label["label"] = self.heipor_remap_fn(label["label"])
            label["source"] = "heipor"
        elif dataset_idx == 2:  # slimbrain_ximea
            label["label"] = self.slimbrain_ximea_remap_fn(label["label"])
            label["source"] = "slimbrain_ximea"
        elif dataset_idx == 3:  # slimbrain_headwall
            label["label"] = self.slimbrain_headwall_remap_fn(label["label"])
            label["source"] = "slimbrain_headwall"
        else:  # hib
            label["source"] = "hib"
        return data, label

    def class_label_to_name(self, idx: int):
        src, inv = self._source_for_idx(idx)
        if src == "slimbrain_headwall":
            return self.slimbrain_headwall_dataset.class_label_to_name(inv(idx))
        elif src == "slimbrain_ximea":
            return self.slimbrain_ximea_dataset.class_label_to_name(inv(idx))
        elif src == "heipor":
            return self.heipor_dataset.class_label_to_name(inv(idx))
        else:
            return self.hib_dataset.class_label_to_name(idx)

    def class_label_to_color(self, idx: int):
        src, inv = self._source_for_idx(idx)
        if src == "slimbrain_headwall":
            return self.slimbrain_headwall_dataset.class_label_to_color(inv(idx))
        elif src == "slimbrain_ximea":
            return self.slimbrain_ximea_dataset.class_label_to_color(inv(idx))
        elif src == "heipor":
            return self.heipor_dataset.class_label_to_color(inv(idx))
        else:
            return self.hib_dataset.class_label_to_color(idx)


class MixedPromptTrainer(PromptSAMFuseHib):
    def __init__(self, model_fn, hparams, logger=None):
        self.model_fn = model_fn
        self.seed = int(hparams.get("seed", None))
        self.rng = np.random.RandomState(self.seed)
        self.hparams = hparams
        self.num_folds = 5

        # hib specific
        self.hib_fold_paths = [
            os.path.join(hparams.get("hib_fold_path"), f"fold_{idx}.json")
            for idx in range(self.num_folds)
        ]

        # heipor specific

        # slimbrain_ximea
        self.slimbrain_ximea_json_path = self.hparams.get("slimbrain_ximea_json_path")
        self.slimbrain_ximea_json = utils.load_json(self.slimbrain_ximea_json_path)
        self.slimbrain_ximea_dataset_root = self.hparams.get("slimbrain_ximea_dataset_root")

        # slimbrain_headwall
        self.slimbrain_headwall_json_path = self.hparams.get("slimbrain_headwall_json_path")
        self.slimbrain_headwall_json = utils.load_json(self.slimbrain_headwall_json_path)
        self.slimbrain_headwall_dataset_root = self.hparams.get("slimbrain_headwall_dataset_root")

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
        self.save_decoder_weights = False

    def prepare(self):
        self.chosen_fold = self.hparams.get("chosen_fold", False)
        assert self.chosen_fold is not None
        # create train hib
        hib_train_dataset = HibDataset(
            json_path=self.hib_fold_paths[self.chosen_fold],
            stage="train",
            transform=self.transform,
            return_rgb=True,
            return_label_rgb=True,
        )

        # create train heipor
        heipor_train_dataset = HeiporDataset(fold_num=self.chosen_fold, stage="train", transform=self.transform)
        # create train slimbrain_ximea
        slimbrain_ximea_train_dataset = SlimbrainXimeaSnapshot(
            dataset_root=self.slimbrain_ximea_dataset_root,
            folder_paths=self.slimbrain_ximea_json[str(self.chosen_fold)],
            stage="train",
            transform=self.transform,
        )
        # create train slimbrain_headwall
        slimbrain_headwall_train_dataset = SlimbrainHeadwallLinescan(
            dataset_root=self.slimbrain_headwall_dataset_root,
            folder_paths=self.slimbrain_headwall_json[str(self.chosen_fold)],
            stage="train",
            transform=self.transform,
        )
        self.train_dataset = MappedMultiConcatDataset(
            hib_dataset=hib_train_dataset,
            heipor_dataset=heipor_train_dataset,
            slimbrain_ximea_dataset=slimbrain_ximea_train_dataset,
            slimbrain_headwall_dataset=slimbrain_headwall_train_dataset,
        )

        # create train loader with weighted sampling so each dataset contributes per mix_ratios
        mix_ratios = self.hparams.get("mix_ratios", {"hib": 1.0, "heipor": 1.0, "slimbrain_ximea": 1.0, "slimbrain_headwall": 1.0})
        n_hib = len(hib_train_dataset)
        n_heipor = len(heipor_train_dataset)
        n_slimbrain_ximea = len(slimbrain_ximea_train_dataset)
        n_slimbrain_headwall = len(slimbrain_headwall_train_dataset)
        # weights per sample (Concat order is [hib, heipor, slimbrain_ximea, slimbrain_headwall])
        hib_w = mix_ratios.get("hib", 1.0) / max(n_hib, 1)
        heipor_w = mix_ratios.get("heipor", 1.0) / max(n_heipor, 1)
        slimbrain_ximea_w = mix_ratios.get("slimbrain_ximea", 1.0) / max(n_slimbrain_ximea, 1)
        slimbrain_headwall_w = mix_ratios.get("slimbrain_headwall", 1.0) / max(n_slimbrain_headwall, 1)
        sample_weights = torch.tensor(
            [hib_w] * n_hib + [heipor_w] * n_heipor + [slimbrain_ximea_w] * n_slimbrain_ximea + [slimbrain_headwall_w] * n_slimbrain_headwall,
            dtype=torch.double,
        )
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights,
            num_samples=n_hib + n_heipor + n_slimbrain_ximea + n_slimbrain_headwall,
            replacement=True,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            sampler=sampler,
            collate_fn=no_collate,
            generator=torch.Generator().manual_seed(self.seed),
        )

        # val dataset
        hib_val_dataset = HibDataset(
            json_path=self.hib_fold_paths[self.chosen_fold],
            stage="validation",
            transform=None,
            return_rgb=True,
            return_label_rgb=True,
        )

        heipor_val_dataset = HeiporDataset(fold_num=self.chosen_fold, stage="val", transform=None)
        # create train slimbrain_ximea
        slimbrain_ximea_val_dataset = SlimbrainXimeaSnapshot(
            dataset_root=self.slimbrain_ximea_dataset_root,
            folder_paths=self.slimbrain_ximea_json[str(self.chosen_fold)],
            stage="val",
            transform=None,
        )
        # create train slimbrain_headwall
        slimbrain_headwall_val_dataset = SlimbrainHeadwallLinescan(
            dataset_root=self.slimbrain_headwall_dataset_root,
            folder_paths=self.slimbrain_headwall_json[str(self.chosen_fold)],
            stage="val",
            transform=None,
        )
        self.val_dataset = MappedMultiConcatDataset(
            hib_dataset=hib_val_dataset,
            heipor_dataset=heipor_val_dataset,
            slimbrain_ximea_dataset=slimbrain_ximea_val_dataset,
            slimbrain_headwall_dataset=slimbrain_headwall_val_dataset,
        )

        # test dataset
        self.hib_test_dataset = HibDataset(
            json_path=self.hib_fold_paths[self.chosen_fold],
            stage="test",
            transform=None,
            return_rgb=True,
            return_label_rgb=True,
        )

        self.heipor_test_dataset = HeiporDataset(fold_num=self.chosen_fold, stage="test", transform=None)

        # create train slimbrain_ximea
        self.slimbrain_ximea_test_dataset = SlimbrainXimeaSnapshot(
            dataset_root=self.slimbrain_ximea_dataset_root,
            folder_paths=self.slimbrain_ximea_json[str(self.chosen_fold)],
            stage="test",
            transform=None,
        )
        # create train slimbrain_headwall
        self.slimbrain_headwall_test_dataset = SlimbrainHeadwallLinescan(
            dataset_root=self.slimbrain_headwall_dataset_root,
            folder_paths=self.slimbrain_headwall_json[str(self.chosen_fold)],
            stage="test",
            transform=None,
        )

        self.loss_fn = FuseLoss(ignore_classes=self.train_dataset.ignore_classes)

        # no validation metrics just keep loss....keep here anyway for placeholder
        self.validation_metric_store = None
        # for test we have two seperate click stores we can set these up later...

    def fit_test(self):
        assert self.chosen_fold is not None
        print(f"Fold: {self.chosen_fold}")
        print("#" * 50)
        if self.logger:
            config = self.hparams.copy()
            config["fold"] = self.chosen_fold
            run_name = f"fold-{self.chosen_fold}"
            wandb.init(
                project=settings.PROJECT_NAME + "_mixed_hib_heipor",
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
            val_only=False,
        )
        best_model.to(self.device)

        # here we test on each dataset individually
        # test hib
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.hib_test_dataset.classes,
                ignore_classes=self.hib_test_dataset.ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]
        self.test(model=best_model, test_dataset=self.hib_test_dataset, test_name="hib_test")
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.heipor_test_dataset.classes,
                ignore_classes=self.heipor_test_dataset.ignore_classes,
                partial=False,
            )
            for _ in range(self.max_number_clicks)
        ]
        # test heipor
        self.test(
            model=best_model,
            test_dataset=self.heipor_test_dataset,
            test_name="heipor_test",
        )
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.slimbrain_ximea_test_dataset.classes,
                ignore_classes=self.slimbrain_ximea_test_dataset.ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]
        # test slimbrain_ximea
        self.test(
            model=best_model,
            test_dataset=self.slimbrain_ximea_test_dataset,
            test_name="slimbrain_ximea_test",
        )
        self.click_metric_stores = [
            MetricKeeper(
                classes=self.slimbrain_headwall_test_dataset.classes,
                ignore_classes=self.slimbrain_headwall_test_dataset.ignore_classes,
                partial=True,
            )
            for _ in range(self.max_number_clicks)
        ]
        # test slimbrain_headwall
        self.test(
            model=best_model,
            test_dataset=self.slimbrain_headwall_test_dataset,
            test_name="slimbrain_headwall_test",
        )
        if self.logger:
            wandb.finish()


model_dict = {
    "finetune_sam2.1_tiny": FinetuneSam2_tiny,
    "finetune_sam2.1_small": FinetuneSam2_small,
    "finetune_sam2.1_base": FinetuneSam2_base,
    "finetune_sam2.1_large": FinetuneSam2_large,
    "finetune_sam2.1_tiny_prompted": SAMSAPrompted_tiny,
    "finetune_sam2.1_small_prompted": SAMSAPrompted_small,
    "finetune_sam2.1_base_prompted": SAMSAPrompted_base,
    "finetune_sam2.1_large_prompted": SAMSAPrompted_large,
    "finetune_sam2.1_large_prompted_mask": SAMSAPrompted_large_mask,
}


def run(model_name: str, chosen_fold: int):
    # first thing we do is set the trainers and hparams
    hparams_hib = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/hib.yaml")))
    hparams_heipor = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/heipor.yaml")))
    hparams_slimbrain_ximea = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/slimbrain_ximea.yaml")))
    hparams_slimbrain_headwall = dict(utils.load_yaml(os.path.join(f"configs/{model_name}/slimbrain_headwall.yaml")))
    assert hparams_heipor.get("model_name") == hparams_hib.get("model_name")
    assert hparams_slimbrain_ximea.get("model_name") == hparams_hib.get("model_name")
    assert hparams_slimbrain_headwall.get("model_name") == hparams_hib.get("model_name")

    # create mixed hparams
    mixed_hparams = hparams_heipor.copy()
    utils.seed_everything(hparams_heipor.get("seed"))

    if mixed_hparams.get("logging"):
        mixed_hparams["GROUP_NAME"] = f"{mixed_hparams.get('model_name')}:{wandb.util.generate_id()}"

    # set hparams
    mixed_hparams["chosen_fold"] = chosen_fold
    mixed_hparams["dataset_name"] = "mix"
    mixed_hparams["num_epochs"] = 20

    # control contribution of each dataset during sampling
    mixed_hparams["mix_ratios"] = {
        "hib": 1.0,
        "heipor": 1.0,
        "slimbrain_ximea": 1.0,
        "slimbrain_headwall": 1.0,
    }

    # dataset specific args (flatten with dataset_ prefix)
    for k, v in hparams_hib.items():
        mixed_hparams[f"hib_{k}"] = v
    for k, v in hparams_heipor.items():
        mixed_hparams[f"heipor_{k}"] = v
    for k, v in hparams_slimbrain_ximea.items():
        mixed_hparams[f"slimbrain_ximea_{k}"] = v
    for k, v in hparams_slimbrain_headwall.items():
        mixed_hparams[f"slimbrain_headwall_{k}"] = v
    
    # get the constructor for the selected model
    try:
        model_fn = model_dict[model_name]
    except KeyError:
        raise SystemExit(
            f"Unknown model_name '{model_name}'. "
            f"Choose one of: {', '.join(model_dict.keys())}"
        )
    
    trainer = MixedPromptTrainer(
        model_fn=model_fn,
        hparams=mixed_hparams,
        logger=mixed_hparams.get("logging"),
    )
    trainer.prepare()
    print("Running experiment")
    trainer.fit_test()

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MixedPromptTrainer with a selected model."
    )
    parser.add_argument(
        "--model-name",
        required=True,
        choices=sorted(model_dict.keys()),
        help="Model key (selects constructor from model_dict).",
    )
    parser.add_argument(
        "--chosen-fold",
        default=4,
        type=int,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.model_name, args.chosen_fold)
