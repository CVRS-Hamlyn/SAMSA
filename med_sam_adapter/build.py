import argparse


def parse_args_orig():
    return argparse.Namespace(
        **{
            "seed": 24,
            "net": "sam",
            "baseline": "unet",
            "encoder": "default",
            "seg_net": "transunet",
            "mod": "sam_adpt",
            "exp_name": "msa_test_isic",
            "type": "map",
            "vis": None,
            "reverse": False,
            "pretrain": False,
            "val_freq": 5,
            "gpu": True,
            "gpu_device": 0,
            "sim_gpu": 0,
            "epoch_ini": 1,
            "image_size": 1024,
            "out_size": 256,
            "patch_size": 2,
            "dim": 512,
            "depth": 1,
            "heads": 16,
            "mlp_dim": 1024,
            "w": 4,
            "b": 2,
            "s": True,
            "warm": 1,
            "lr": 1e-4,
            "uinch": 1,
            "imp_lr": 3e-4,
            "weights": 0,
            "base_weights": 0,
            "sim_weights": 0,
            "distributed": "none",
            "dataset": "isic",
            "sam_ckpt": None,
            "thd": False,
            "chunk": None,
            "num_sample": 4,
            "roi_size": 96,
            "evl_chunk": None,
            "mid_dim": None,
            "multimask_output": 1,
            "data_path": "../data",
        }
    )


def parse_args():
    return argparse.Namespace(
        **{
            "seed": 24,
            "net": "sam",
            "baseline": "unet",
            "encoder": "default",
            "seg_net": "transunet",
            "mod": "sam_adpt",
            "exp_name": "msa_test_isic",
            "type": "map",
            "vis": None,
            "reverse": False,
            "pretrain": False,
            "val_freq": 5,
            "gpu": True,
            "gpu_device": 0,
            "sim_gpu": 0,
            "epoch_ini": 1,
            "image_size": 768,
            "out_size": 256,
            "patch_size": 2,
            "dim": 512,
            "depth": 1,
            "heads": 16,
            "mlp_dim": 1024,
            "w": 4,
            "b": 2,
            "s": True,
            "warm": 1,
            "lr": 1e-4,
            "uinch": 1,
            "imp_lr": 3e-4,
            "weights": 0,
            "base_weights": 0,
            "sim_weights": 0,
            "distributed": "none",
            "dataset": "isic",
            "sam_ckpt": None,
            "thd": False,
            "chunk": None,
            "num_sample": 4,
            "roi_size": 96,
            "evl_chunk": None,
            "mid_dim": None,
            "multimask_output": 1,
            "data_path": "../data",
        }
    )


def get_medsamadapter(args):
    from .sam import SamPredictor, sam_model_registry
    from .sam.utils.transforms import ResizeLongestSide

    options = ["default", "vit_b", "vit_l", "vit_h"]
    if args.encoder not in options:
        raise ValueError(
            "Invalid encoder option. Please choose from: {}".format(options)
        )
    else:
        net = sam_model_registry[args.encoder](args, checkpoint=args.sam_ckpt)
    return net


if __name__ == "__main__":
    args = parse_args()
    args.sam_ckpt = "med_sam_adapter/checkpoint/sam_vit_b_01ec64.pth"
    net = get_medsamadapter(args)
    print(dir(net))
