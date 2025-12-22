import gradio as gr
import numpy as np
import cv2
from PIL import Image
import torch
import os
from datetime import datetime
import main
import inspect
from automask import CustomAutomaticMaskGenerator, masks_to_clean_overlay

# --- Setup ---
hparams = main.parser()
trainer, model = main.load_trainer_model(hparams)
trainer.prepare()
test_dataset = trainer.test_datasets[0]

if inspect.isclass(model):
    print("Model was loaded as a class type. Instantiating now...")
    model = model()

if hparams.get('from_pretrained', False):
    pretrained_model_path = hparams.get("weight_path")
    model.load_model_from_path(path=pretrained_model_path)

# --- Global state ---
current_idx = 0
masks_memory = {}  # Store raw masks per image

# --- Automask setup ---
custom_amg = CustomAutomaticMaskGenerator(model=model, points_per_side=32)

# --- Vectorized NMS ---
def vectorized_nms(masks, scores, iou_threshold=0.5):
    """
    Vectorized NMS for masks (works with NumPy arrays)
    masks: (N,H,W) binary masks
    scores: (N,) confidence scores
    """
    if len(masks) == 0:
        return []

    N = masks.shape[0]
    masks_flat = masks.reshape(N, -1)
    areas = masks_flat.sum(axis=1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        rest = order[1:]
        inter = np.minimum(masks_flat[i], masks_flat[rest]).sum(axis=1)
        union = areas[i] + areas[rest] - inter
        iou = inter / (union + 1e-6)
        order = rest[iou <= iou_threshold]

    return keep

# --- Compute masks once ---
def compute_masks(idx):
    x, label, rgb, label_rgb = trainer.unpack_dataset(test_dataset[idx])
    masks = custom_amg.generate(hsi=x, rgb=Image.fromarray(rgb))  # float masks, could be torch tensor
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy()  # convert to NumPy for NMS
    masks_memory[idx] = {
        "raw_masks": masks,
        "rgb": rgb,
        "label_rgb": label_rgb
    }
    return rgb, label_rgb, masks

# --- Display function with threshold and NMS ---
def display_image_and_run(idx, threshold=0.8, nms_toggle=False, nms_iou=0.25):
    if idx not in masks_memory:
        rgb, label_rgb, masks = compute_masks(idx)
    else:
        rgb = masks_memory[idx]["rgb"]
        label_rgb = masks_memory[idx]["label_rgb"]
        masks = masks_memory[idx]["raw_masks"]

    # Ensure masks are NumPy arrays
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy()

    # NMS toggle
    if nms_toggle:
        scores = masks.max(axis=(1, 2))  # max value per mask
        keep = vectorized_nms(masks > threshold, scores, iou_threshold=nms_iou)
        masks = masks[keep]

    masks_thresh = masks > threshold
    overlay_image = masks_to_clean_overlay(rgb, masks_thresh, alpha=threshold, borders=True)

    return rgb, label_rgb, overlay_image

def next_image(threshold=0.8, nms_toggle=False, nms_iou=0.5):
    global current_idx
    current_idx = min(len(test_dataset) - 1, current_idx + 1)
    return display_image_and_run(current_idx, threshold, nms_toggle, nms_iou)

def prev_image(threshold=0.8, nms_toggle=False, nms_iou=0.5):
    global current_idx
    current_idx = max(0, current_idx - 1)
    return display_image_and_run(current_idx, threshold, nms_toggle, nms_iou)

def export_results(original_rgb, label_rgb, overlay_image):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    export_folder_path = os.path.join("exports", timestamp)
    os.makedirs(export_folder_path, exist_ok=True)
    export_files = []
    if original_rgb is not None:
        filename = os.path.join(export_folder_path, "original_rgb.png")
        cv2.imwrite(filename, cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR))
        export_files.append(filename)
    if label_rgb is not None:
        filename = os.path.join(export_folder_path, "ground_truth_label.png")
        cv2.imwrite(filename, cv2.cvtColor(label_rgb, cv2.COLOR_RGB2BGR))
        export_files.append(filename)
    if overlay_image is not None:
        filename = os.path.join(export_folder_path, "segmentation_overlay.png")
        cv2.imwrite(filename, cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR))
        export_files.append(filename)
    return gr.File(value=export_files, visible=True, label=f"Downloads for {timestamp}")

# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("# Automatic Segmentation (Demo Version)")

    threshold_slider = gr.Slider(0, 1, value=0.8, label="Mask Threshold", step=0.01)
    nms_toggle = gr.Checkbox(label="Apply NMS", value=False)
    nms_iou_slider = gr.Slider(0, 1, value=0.5, label="NMS IoU Threshold", step=0.01)

    with gr.Row():
        prev_btn = gr.Button("← Prev")
        next_btn = gr.Button("Next →")
        export_btn = gr.Button("Export Results", variant="primary")

    with gr.Row():
        with gr.Column():
            canvas = gr.Image(type="numpy", label="Input Image", height=400)
            label_img_display = gr.Image(type="numpy", label="Ground Truth Label")

        with gr.Column():
            overlay_preview_img = gr.Image(type="numpy", label="Segmentation Overlay Preview", height=400)
            download_files = gr.File(label="Exported Files", visible=False)

    # --- Event listeners ---
    inputs = [gr.State(0), threshold_slider, nms_toggle, nms_iou_slider]

    demo.load(
        display_image_and_run,
        inputs=inputs,
        outputs=[canvas, label_img_display, overlay_preview_img]
    )

    next_btn.click(
        next_image,
        inputs=inputs[1:],  # skip state
        outputs=[canvas, label_img_display, overlay_preview_img]
    )

    prev_btn.click(
        prev_image,
        inputs=inputs[1:],
        outputs=[canvas, label_img_display, overlay_preview_img]
    )

    threshold_slider.change(
        display_image_and_run,
        inputs=inputs,
        outputs=[canvas, label_img_display, overlay_preview_img]
    )
    nms_toggle.change(
        display_image_and_run,
        inputs=inputs,
        outputs=[canvas, label_img_display, overlay_preview_img]
    )
    nms_iou_slider.change(
        display_image_and_run,
        inputs=inputs,
        outputs=[canvas, label_img_display, overlay_preview_img]
    )

    export_btn.click(
        export_results,
        inputs=[canvas, label_img_display, overlay_preview_img],
        outputs=[download_files]
    )

demo.launch(share=True)
