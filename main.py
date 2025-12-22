import argparse

import torch

import utils
import wandb
from models import (
    PCC,
    SAM,
    CosineSim,
    EqualizedPCC,
    EqualizedSAM,
    FinetuneSam2_base,
    FinetuneSam2_base_hires,
    FinetuneSam2_large,
    FinetuneSam2_large_hires,
    FinetuneSam2_small,
    FinetuneSam2_small_hires,
    FinetuneSam2_tiny,
    FinetuneSam2_tiny_hires,
    MedSamAdapter,
    Sam2_base,
    Sam2_large,
    Sam2_large_SAMUNet,
    Sam2_small,
    Sam2_tiny,
    Sam2SAMIntersection,
    SAMSAPrompted_base,
    SAMSAPrompted_large,
    SAMSAPrompted_large_mask,
    SAMSAPrompted_small,
    SAMSAPrompted_tiny,
    ThresholdSAM,
)
from trainers import (
    PromptSAMFuseHeipor,
    PromptSAMFuseHib,
    PromptSAMFuseSlimbrain,
    SpectralSpatialHeipor,
    SpectralSpatialHib,
    SpectralSpatialMsi,
    SpectralSpatialSlimbrain,
)

trainable_models = [
    "sam2sam_unet",
    "finetune_sam2.1_tiny",
    "finetune_sam2.1_small",
    "finetune_sam2.1_base",
    "finetune_sam2.1_large",
    "finetune_sam2.1_tiny_hires",
    "finetune_sam2.1_small_hires",
    "finetune_sam2.1_base_hires",
    "finetune_sam2.1_large_hires",
    "med_sam_adapter",
    "finetune_sam2.1_tiny_prompted",
    "finetune_sam2.1_small_prompted",
    "finetune_sam2.1_base_prompted",
    "finetune_sam2.1_large_prompted",
]


def load_trainer_model(hparams: dict, seed: int = 0):
    global trainable_models
    utils.seed_everything(seed)
    # some faster kernels if available
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if hparams.get("logging"):
        hparams["GROUP_NAME"] = (
            f"{hparams.get('model_name')}:{wandb.util.generate_id()}"
        )

    # choose model
    if hparams.get("model_name") == "sam":
        model = SAM()
    elif hparams.get("model_name") == "pcc":
        model = PCC()
    elif hparams.get("model_name") == "cosine_sim":
        model = CosineSim()
    elif hparams.get("model_name") == "threshold_sam":
        model = ThresholdSAM()
    elif hparams.get("model_name") == "sam2.1_tiny":
        model = Sam2_tiny()
    elif hparams.get("model_name") == "sam2.1_small":
        model = Sam2_small()
    elif hparams.get("model_name") == "sam2.1_base":
        model = Sam2_base()
    elif hparams.get("model_name") == "sam2.1_large":
        model = Sam2_large()
    elif hparams.get("model_name") == "equalized_sam":
        model = EqualizedSAM()
    elif hparams.get("model_name") == "equalized_pcc":
        model = EqualizedPCC()
    elif hparams.get("model_name") == "sam2sam_intersection":
        model = Sam2SAMIntersection()
    elif hparams.get("model_name") == "sam2sam_unet":
        model = Sam2_large_SAMUNet
    elif hparams.get("model_name") == "finetune_sam2.1_tiny":
        model = FinetuneSam2_tiny
    elif hparams.get("model_name") == "finetune_sam2.1_small":
        model = FinetuneSam2_small
    elif hparams.get("model_name") == "finetune_sam2.1_base":
        model = FinetuneSam2_base
    elif hparams.get("model_name") == "finetune_sam2.1_large":
        model = FinetuneSam2_large
    elif hparams.get("model_name") == "finetune_sam2.1_tiny_hires":
        model = FinetuneSam2_tiny_hires
    elif hparams.get("model_name") == "finetune_sam2.1_small_hires":
        model = FinetuneSam2_small_hires
    elif hparams.get("model_name") == "finetune_sam2.1_base_hires":
        model = FinetuneSam2_base_hires
    elif hparams.get("model_name") == "finetune_sam2.1_large_hires":
        model = FinetuneSam2_large_hires
    elif hparams.get("model_name") == "med_sam_adapter":
        model = MedSamAdapter
    elif hparams.get("model_name") == "finetune_sam2.1_tiny_prompted":
        model = SAMSAPrompted_tiny
    elif hparams.get("model_name") == "finetune_sam2.1_small_prompted":
        model = SAMSAPrompted_small
    elif hparams.get("model_name") == "finetune_sam2.1_base_prompted":
        model = SAMSAPrompted_base
    elif hparams.get("model_name") == "finetune_sam2.1_large_prompted":
        model = SAMSAPrompted_large
    elif hparams.get("model_name") == "finetune_sam2.1_large_prompted_mask":
        model = SAMSAPrompted_large_mask
    else:
        raise NotImplementedError(f"{hparams.get('model_name')} not found")

    # choose trainer (based on dataset for now)
    if (hparams.get("dataset_name") in ["hib"]) and (
        hparams.get("model_name") in trainable_models
    ):
        trainer = PromptSAMFuseHib(
            model_fn=model, hparams=hparams, logger=hparams.get("logging")
        )
    elif (hparams.get("dataset_name") in ["heipor"]) and (
        hparams.get("model_name") in trainable_models
    ):
        trainer = PromptSAMFuseHeipor(
            model_fn=model, hparams=hparams, logger=hparams.get("logging")
        )
    elif (
        hparams.get("dataset_name") in ["slimbrain_headwall", "slimbrain_ximea"]
    ) and (hparams.get("dataset_name") in ["slimbrain_headwall", "slimbrain_ximea"]):
        trainer = PromptSAMFuseSlimbrain(
            model_fn=model, hparams=hparams, logger=hparams.get("logging")
        )
    elif hparams.get("dataset_name") in ["hib"]:
        trainer = SpectralSpatialHib(
            model=model, hparams=hparams, logger=hparams.get("logging")
        )
    elif hparams.get("dataset_name") in ["heipor"]:
        trainer = SpectralSpatialHeipor(
            model=model, hparams=hparams, logger=hparams.get("logging")
        )
    elif hparams.get("dataset_name") in ["msi"]:
        trainer = SpectralSpatialMsi(
            model=model, hparams=hparams, logger=hparams.get("logging")
        )
    elif hparams.get("dataset_name") in ["slimbrain_headwall", "slimbrain_ximea"]:
        trainer = SpectralSpatialSlimbrain(
            model=model, hparams=hparams, logger=hparams.get("logging")
        )
    else:
        raise NotImplementedError()

    return trainer, model


def main(hparams_dict: dict):
    # seed random
    trainer, _ = load_trainer_model(hparams_dict, hparams_dict.get("seed"))
    # here we check if can load weights
    from_pretrained = hparams_dict.get("from_pretrained", False)
    # here we may only want to run test set
    test_only = hparams_dict.get("test_only", False)
    val_only = hparams_dict.get("val_only", False)
    # chosen fold
    chosen_fold = hparams_dict.get("chosen_fold", None)
    # run
    trainer.prepare()
    trainer.fit_test(
        chosen_fold=chosen_fold,
        from_pretrained=from_pretrained,
        test_only=test_only,
        val_only=val_only,
    )


def parser():
    # Create the initial ArgumentParser to get the config path
    parser = argparse.ArgumentParser(description="Adv-SAM")
    parser.add_argument(
        "--config",
        type=str,
        help="Path to the config YAML file",
        default="configs/test.yaml",
    )
    initial_args, remaining_args = parser.parse_known_args()

    # Load the YAML configuration
    config = utils.load_yaml(initial_args.config)

    # Create a new parser and set the defaults from the config
    parser = argparse.ArgumentParser(description="Adv-SAM")
    parser.set_defaults(**config)  # Load defaults from config

    # Add arguments to the parser
    # (use the same keys as in the config for overwriting to work)
    for key, value in config.items():
        if isinstance(value, bool):
            parser.add_argument(
                f"--{key}",
                action=argparse.BooleanOptionalAction,
                help=f"Config parameter: {key}",
            )
        else:
            parser.add_argument(
                f"--{key}", type=type(value), help=f"Config parameter: {key}"
            )

    # args to definitely add
    parser.add_argument("--test_only", action="store_true", help="Only run test")

    parser.add_argument("--val_only", action="store_true", help="Only run val")

    parser.add_argument("--from_pretrained", action="store_true")
    parser.add_argument(
        "--weight_path",
        type=str,
    )
    parser.add_argument("--chosen_fold", type=int, default=None)
    parser.add_argument("--img_idx", type=int, default=None)
    # Parse remaining args to allow for command-line overwrites
    hparams = parser.parse_args(remaining_args)
    return vars(hparams)


if __name__ == "__main__":
    hparams = parser()
    print("hparams:")
    print(hparams)
    main(hparams)
