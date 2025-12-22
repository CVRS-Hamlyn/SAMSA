import argparse
import utils
from trainers import (
    SpectralSpatialHib,
    SpectralSpatialHeipor,
    PromptSAMFuseHib,
    PromptSAMFuseHeipor
)
from models import (
    SAM,
    ThresholdSAM,
    PCC,
    Sam2,
    CosineSim,
    EqualizedSAM,
    EqualizedPCC,
    Sam2SAMIntersection,
    FinetuneSAM2,
    FinetuneSAM2HiRes,
    Sam2SAMUNet,
    FinetuneSAM2HiResAddtion,
    TesterFinetuneSAM2HiRes
)
import wandb
import torch


trainable_models = ["finetune_sam2", "finetune_sam2_hi_res", "finetune_sam2_prompt_embedding", "sam2sam_unet", "finetune_sam2_focal_hi_res", "finetune_sam2_hi_res_pcc", "finetune_sam2_multi_hi_res", "finetune_sam2_hi_res_residual", "finetune_sam2_hi_res_film", "finetune_sam2_hi_res_adaptive", "finetune_sam2_guassian_hi_res", "finetune_sam2_hi_res_addition", "tester_finetune_sam2_hi_res"]


def load_trainer_model(hparams: dict, seed: int = 0):
    global trainable_models
    utils.seed_everything(seed)
    # some faster kernels if available
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if hparams.get("logging"):
        hparams["GROUP_NAME"] = (f"{hparams.get('model_name')}:{wandb.util.generate_id()}")

    # choose model
    if hparams.get("model_name") == "sam":
        model = SAM()
    elif hparams.get("model_name") == "pcc":
        model = PCC()
    elif hparams.get("model_name") == "cosine_sim":
        model = CosineSim()
    elif hparams.get("model_name") == "threshold_sam":
        model = ThresholdSAM()
    elif hparams.get("model_name") == "sam2":
        model = Sam2()
    elif hparams.get("model_name") == "equalized_sam":
        model = EqualizedSAM()
    elif hparams.get("model_name") == "equalized_pcc":
        model = EqualizedPCC()
    elif hparams.get("model_name") == "sam2sam_intersection":
        model = Sam2SAMIntersection()
    elif hparams.get("model_name") == "tester_finetune_sam2_hi_res":
        model = TesterFinetuneSAM2HiRes
    elif hparams.get("model_name") == "finetune_sam2":
        model = FinetuneSAM2
    elif hparams.get("model_name") == "finetune_sam2_hi_res":
        model = FinetuneSAM2HiRes
    elif hparams.get("model_name") == "finetune_sam2_hi_res_addition":
        model = FinetuneSAM2HiResAddtion
    elif hparams.get("model_name") == "sam2sam_unet":
        model = Sam2SAMUNet
    else:
        raise NotImplementedError(f'{hparams.get("model_name")} not found')

    # choose trainer (based on dataset for now)
    if (hparams.get("dataset_name") in ["hib"]) and (hparams.get("model_name") in trainable_models):
        trainer = PromptSAMFuseHib(
            model_fn=model,
            hparams=hparams,
            logger=hparams.get("logging")
        )
    elif (hparams.get("dataset_name") in ["heipor"]) and (hparams.get("model_name") in trainable_models):
        trainer = PromptSAMFuseHeipor(
            model_fn=model,
            hparams=hparams,
            logger=hparams.get("logging")
        )
    elif (hparams.get("dataset_name") in ["hib"]):
        trainer = SpectralSpatialHib(
            model=model,
            hparams=hparams,
            logger=hparams.get("logging")
        )
    elif (hparams.get("dataset_name") in ["heipor"]):
        trainer = SpectralSpatialHeipor(
            model=model,
            hparams=hparams,
            logger=hparams.get("logging")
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
    trainer.fit_test(chosen_fold=chosen_fold, from_pretrained=from_pretrained, test_only=test_only, val_only=val_only)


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
                help=f"Config parameter: {key}"
            )
        else:
            parser.add_argument(
                f"--{key}", 
                type=type(value), 
                help=f"Config parameter: {key}"
            )
    
    # args to definitely add
    parser.add_argument(
               "--test_only", 
               action="store_true",
               help="Only run test"
           )
    
    parser.add_argument(
               "--val_only", 
               action="store_true",
               help="Only run val"
           )
        
    parser.add_argument(
               "--from_pretrained",
               action="store_true"
           )
    parser.add_argument(
        "--weight_path",
        type=str,
    )
    parser.add_argument(
        "--chosen_fold",
        type=int,
        default=None
    )
    parser.add_argument(
        "--img_idx",
        type=int,
        default=None
    )
    # Parse remaining args to allow for command-line overwrites
    hparams = parser.parse_args(remaining_args)
    return vars(hparams)


if __name__ == "__main__":
    hparams = parser()
    print("hparams:")
    print(hparams)
    main(hparams)