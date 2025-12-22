import os
import torch
import numpy as np
from PIL import Image, ImageDraw
import main
from trainers import BaseTrainer
from models import BaseModel
import matplotlib.pyplot as plt


def hex_to_rgb(value):
    value = value.lstrip('#')
    lv = len(value)
    return tuple(int(value[i:i + lv // 3], 16) for i in range(0, lv, lv // 3))


def run(model: BaseModel, trainer: BaseTrainer, fold_idx: int, img_idx: int):
    model_name = trainer.hparams["model_name"]
    save_dir_path = os.path.join("figs", model_name, str(fold_idx), str(img_idx))
    os.makedirs(save_dir_path, exist_ok=True)

    # get test_dataset
    test_dataset = trainer.test_datasets[fold_idx]
    test_sample = test_dataset[img_idx]
    
    with torch.no_grad():
        # unpack
        x, label, rgb, label_rgb = trainer.unpack_dataset(test_sample)

        # save label_rgb and rgb
        Image.fromarray(rgb).save(os.path.join(save_dir_path, "psuedo_rgb.png"))
        Image.fromarray(label_rgb).save(os.path.join(save_dir_path, "label_rgb.png"))

        # run over each class and save result
        for cls in torch.tensor(sorted(torch.unique(label).tolist()), device=label.device):
            if cls in test_dataset.ignore_classes:
                continue

            cls_name = test_dataset.class_label_to_name(cls.item())
            cls_color = test_dataset.class_label_to_color(cls.item())  # (R, G, B)
            if isinstance(cls_color, str):
                cls_color_opencv = hex_to_rgb(cls_color)
            else:
                cls_color_opencv = tuple(int(c * 255) for c in cls_color)
            foreground = (label == cls)
            center_i, center_j = trainer.get_largest_cc_center(foreground.cpu().numpy())
            clicks = [(center_i, center_j)]

            sim = model(x, rgb, clicks)
            sim = model.convert_to_sim(sim)
            thresholded_sim = sim > 0.5  # Binary mask

            # Convert tensor to numpy array
            sim_np = sim.cpu().numpy()
            # File paths
            save_path_cmap = os.path.join(save_dir_path, f"sim_cls_{cls_name}_cmap.png")
            save_path_cmap_colorbar = os.path.join(save_dir_path, f"sim_cls_{cls_name}_cmap_colorbar.png")

            # 1. Save heatmap only (without axes or colorbar)
            plt.figure(figsize=(5, 5))
            plt.imshow(sim_np, cmap='magma')
            plt.axis('off')  # Remove axes
            plt.savefig(save_path_cmap, bbox_inches='tight', pad_inches=0, dpi=300)
            plt.close()

            # 2. Save heatmap with colorbar
            plt.figure(figsize=(5, 5))
            plt.imshow(sim_np, cmap='magma')
            plt.colorbar()  # Add colorbar
            plt.axis('off')  # Remove axes for a clean look
            plt.savefig(save_path_cmap_colorbar, bbox_inches='tight', pad_inches=0.1, dpi=300)
            plt.close()



            # Convert thresholded similarity map to binary image
            thresholded_np = (thresholded_sim.cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(thresholded_np).save(os.path.join(save_dir_path, f"thresholded_sim_cls_{cls_name}.png"))

            # Draw click on RGB image
            rgb_with_click = Image.fromarray(rgb)
            draw = ImageDraw.Draw(rgb_with_click)
            click_radius = 5
            draw.ellipse(
                [(center_j - click_radius, center_i - click_radius), (center_j + click_radius, center_i + click_radius)],
                fill=cls_color_opencv,
                outline=(0, 0, 0)  # Optional: black outline for visibility
            )
            rgb_with_click.save(os.path.join(save_dir_path, f"rgb_with_click_cls_{cls_name}.png"))


if __name__ == '__main__':
    # load config
    hparams = main.parser()
    print(hparams)
    # load trainer and model
    trainer, model = main.load_trainer_model(hparams)
    trainer.prepare()
    test_dataset = trainer.test_datasets[0]

    # if trained model, load it from hparmas
    if hparams.get("model_name") in main.trainable_models:
        weight_path = hparams.get("weight_path", False)
        assert weight_path
        model = trainer.model_fn()
        model.load_model_from_path(weight_path)
    else:
        model = trainer.model
    
    # run with model and train_set
    img_idx = hparams.get("img_idx", None)
    assert img_idx is not None 

    # choose fold
    fold_idx = hparams.get("chosen_fold", None)
    assert fold_idx is not None

    run(model, trainer, fold_idx=fold_idx, img_idx=img_idx)
    # for img_idx in range(len(trainer.test_datasets[fold_idx])):
        # run(model, trainer, fold_idx=fold_idx, img_idx=img_idx)

