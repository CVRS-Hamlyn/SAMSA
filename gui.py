import gradio as gr
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
import main
import inspect

hparams = main.parser()
trainer, model = main.load_trainer_model(hparams)
trainer.prepare()
if "chosen_fold" not in hparams:
    hparams["chosen_fold"] = 0
test_dataset = trainer.test_datasets[hparams["chosen_fold"]]

if inspect.isclass(model):
    print("Model was loaded as a class type. Instantiating now...")
    model = model()

if hparams.get('from_pretrained', False):
    pretrained_model_path = hparams.get("weight_path")
    model.load_model_from_path(path=pretrained_model_path)

# --- Global state ---
current_idx = 0
points = []  # list of (y, x) clicks

def load_image(idx):
    """Load image + label for index idx."""
    data = test_dataset[idx]
    x, label, rgb, label_rgb = trainer.unpack_dataset(data)
    return rgb, x, label_rgb

def display_image(idx):
    """Loads and displays the initial image, populating the states."""
    rgb, x, label_rgb = load_image(idx)
    # Return data to components and populate image_state, hsi_state, label_img_state,
    # and clear segmentation_result_state, overlay preview, and reset slider
    return rgb, label_rgb, rgb, label_rgb, x, None, None, gr.update(value=0.5)

def run_segmentation(rgb_data, hsi_data, vmin, vmax):
    """
    Performs model inference.
    Returns both the colored map for display and the raw numpy map for export.
    """
    global points
    if not points:
        # Return a black image for display and None for the raw map if no points
        # Also clear the overlay preview
        return np.zeros_like(rgb_data), None, np.zeros_like(rgb_data)

    filtered_hsi = hsi_data
    
    with torch.no_grad():
        # points = [(y, x) for (x, y) in points]
        sim = model(filtered_hsi, rgb_data, points)

    raw_segmentation_map = sim.cpu().numpy()
    normalized = np.clip((raw_segmentation_map - vmin) / (vmax - vmin), 0, 1)
    colored_map = (plt.cm.magma(normalized) * 255).astype(np.uint8)[:, :, :3]

    # Automatically generate an initial overlay for the preview using a default threshold
    initial_overlay = create_segmentation_overlay(rgb_data, raw_segmentation_map, threshold=0.5)
    
    return colored_map, raw_segmentation_map, initial_overlay

def update_overlay_preview(rgb_data, raw_segmentation_map, threshold):
    """Updates the segmentation overlay preview when the threshold slider changes."""
    if rgb_data is None or raw_segmentation_map is None:
        return np.zeros_like(rgb_data) if rgb_data is not None else None
    
    return create_segmentation_overlay(rgb_data, raw_segmentation_map, threshold)


def add_point_and_segment(original_image, hsi_data, vmin, vmax, overlay_threshold, evt: gr.SelectData):
    """
    Called on click. Adds a point, redraws the canvas, and runs segmentation.
    """
    global points
    points.append((evt.index[1], evt.index[0]))  # (y, x)

    img_copy = original_image.copy()
    for (y, x) in points:
        cv2.circle(img_copy, (x, y), 5, (0, 0, 255), -1)
    
    colored_map, raw_map, initial_overlay = run_segmentation(original_image, hsi_data, vmin, vmax)
    
    return img_copy, f"Selected points: {points}", colored_map, raw_map, initial_overlay

def reset_and_clear(original_image):
    """
    Called on reset. Clears points, restores original image, and clears segmentation.
    """
    global points
    points = []
    
    if isinstance(original_image, torch.Tensor):
        h, w, _ = original_image.shape
        blank_image = np.zeros((h, w, 3), dtype=np.uint8)
    else:
        blank_image = np.zeros_like(original_image)
    
    return original_image, "Points reset.", blank_image, None, blank_image, gr.update(value=0.5) # Reset overlay and slider

def next_image():
    """Loads the next image and updates the UI and states."""
    global current_idx, points
    current_idx = min(len(test_dataset) - 1, current_idx + 1)
    points = []
    rgb, x, label_rgb = load_image(current_idx)
    return rgb, label_rgb, rgb, label_rgb, x, None, None, gr.update(value=0.5)

def prev_image():
    """Loads the previous image and updates the UI and states."""
    global current_idx, points
    current_idx = max(0, current_idx - 1)
    points = []
    rgb, x, label_rgb = load_image(current_idx)
    return rgb, label_rgb, rgb, label_rgb, x, None, None, gr.update(value=0.5)

def create_segmentation_overlay(rgb_image, raw_segmentation_map, threshold=0.5, color=(0, 255, 0), alpha=0.5):
    """Creates a modern-looking segmentation overlay."""
    if raw_segmentation_map is None:
        return rgb_image if rgb_image is not None else None
    
    if isinstance(rgb_image, torch.Tensor):
        rgb_image = rgb_image.cpu().numpy()
    rgb_image_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR) # Convert to BGR for opencv ops

    mask = (raw_segmentation_map > threshold).astype(np.uint8) * 255
    
    colored_mask = np.zeros_like(rgb_image_bgr)
    colored_mask[mask == 255] = color

    overlay_image = cv2.addWeighted(rgb_image_bgr, 1 - alpha, colored_mask, alpha, 0)
    return cv2.cvtColor(overlay_image, cv2.COLOR_BGR2RGB) # Convert back to RGB for Gradio


def export_results(original_rgb, label_rgb, raw_similarity_map, vmin, vmax, overlay_threshold):
    """
    Saves results to a time-stamped folder and provides them for download.
    """
    global points
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    export_folder_path = os.path.join("exports", timestamp)
    os.makedirs(export_folder_path, exist_ok=True)
    
    export_files = []

    # Save parameters to a JSON file
    parameters = {
        "current_image_index": current_idx,
        "vmin": vmin,
        "vmax": vmax,
        "overlay_threshold": overlay_threshold,
        "click_points_yx": points
    }
    
    # --- MODIFICATION ---
    # Convert the hparams Namespace to a dict and add it to the parameters
    parameters["hparams"] = hparams
    # --- END MODIFICATION ---

    params_filepath = os.path.join(export_folder_path, "parameters.json")
    with open(params_filepath, 'w') as f:
        json.dump(parameters, f, indent=4)
    export_files.append(params_filepath)

    # Save the original RGB image
    if original_rgb is not None:
        filename = os.path.join(export_folder_path, "original_rgb.png")
        if isinstance(original_rgb, torch.Tensor):
            cv2.imwrite(filename, cv2.cvtColor(original_rgb.cpu().numpy(), cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(filename, cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR))
        export_files.append(filename)

    # Create and save the RGB image with prompt clicks overlayed
    if original_rgb is not None and points:
        if isinstance(original_rgb, torch.Tensor):
            rgb_with_prompts = original_rgb.cpu().numpy().copy()
        else:
            rgb_with_prompts = original_rgb.copy()
        
        for (y, x) in points:
            cv2.circle(rgb_with_prompts, (x, y), 5, (0, 0, 255), -1) # Blue circle, filled
            
        filename = os.path.join(export_folder_path, "rgb_with_prompts.png")
        cv2.imwrite(filename, cv2.cvtColor(rgb_with_prompts, cv2.COLOR_RGB2BGR))
        export_files.append(filename)

    # Save the ground truth label
    if label_rgb is not None:
        filename = os.path.join(export_folder_path, "ground_truth_label.png")
        cv2.imwrite(filename, cv2.cvtColor(label_rgb, cv2.COLOR_RGB2BGR))
        export_files.append(filename)

    # Save similarity and segmentation maps
    if raw_similarity_map is not None:
        # Save the visual colormapped similarity map as a PNG
        normalized = np.clip((raw_similarity_map - vmin) / (vmax - vmin), 0, 1)
        colored_map = (plt.cm.magma(normalized) * 255).astype(np.uint8)[:, :, :3]
        sim_filename = os.path.join(export_folder_path, "similarity_map_colored.png")
        cv2.imwrite(sim_filename, cv2.cvtColor(colored_map, cv2.COLOR_RGB2BGR))
        export_files.append(sim_filename)
        
        # Create and save the binary segmentation map using the threshold
        binary_map = (raw_similarity_map > overlay_threshold).astype(np.uint8)
        seg_filename = os.path.join(export_folder_path, "binary_segmentation_map.npy")
        np.save(seg_filename, binary_map)
        export_files.append(seg_filename)
        
        # Save the visual overlay using the provided overlay_threshold
        overlay_image = create_segmentation_overlay(original_rgb, raw_similarity_map, threshold=overlay_threshold)
        filename = os.path.join(export_folder_path, "segmentation_overlay.png")
        cv2.imwrite(filename, cv2.cvtColor(overlay_image, cv2.COLOR_BGR2RGB))
        export_files.append(filename)
    
    return gr.File(value=export_files, visible=True, label=f"Downloads for {timestamp}")


# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("# Interactive Segmentation (Live Demo with Export & Overlay Preview)")
    
    image_state = gr.State()
    label_img_state = gr.State()
    hsi_state = gr.State()
    segmentation_result_state = gr.State()

    with gr.Row():
        prev_btn = gr.Button("← Prev")
        next_btn = gr.Button("Next →")
        reset_btn = gr.Button("Reset Points")
        export_btn = gr.Button("Export Results", variant="primary")

    with gr.Row():
        with gr.Column():
            canvas = gr.Image(type="numpy", label="Input Image", height=400)
            info = gr.Label("Click on the image to add points")
            label_img_display = gr.Image(type="numpy", label="Ground Truth Label")

        with gr.Column():
            result_img = gr.Image(type="numpy", label="Segmentation Result (Colormap)", height=400)
            vmin_slider = gr.Slider(0.0, 1.0, value=0.0, step=0.0001, label="Vmin")
            vmax_slider = gr.Slider(0.0, 1.0, value=1.0, step=0.0001, label="Vmax")
        
        with gr.Column():
            overlay_preview_img = gr.Image(type="numpy", label="Segmentation Overlay Preview", height=400)
            overlay_threshold_slider = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Overlay Threshold")
            download_files = gr.File(label="Exported Files", visible=False)

    # --- Event Listeners ---
    
    demo.load(
        display_image,
        inputs=gr.State(0),
        outputs=[canvas, label_img_display, image_state, label_img_state, hsi_state, 
                 segmentation_result_state, overlay_preview_img, overlay_threshold_slider]
    )

    canvas.select(
        add_point_and_segment,
        inputs=[image_state, hsi_state, vmin_slider, vmax_slider, overlay_threshold_slider],
        outputs=[canvas, info, result_img, segmentation_result_state, overlay_preview_img]
    )

    reset_btn.click(
        reset_and_clear,
        inputs=[image_state],
        outputs=[canvas, info, result_img, segmentation_result_state, overlay_preview_img, overlay_threshold_slider]
    )

    next_btn.click(
        next_image,
        outputs=[canvas, label_img_display, image_state, label_img_state, hsi_state, 
                 segmentation_result_state, overlay_preview_img, overlay_threshold_slider]
    )
    prev_btn.click(
        prev_image,
        outputs=[canvas, label_img_display, image_state, label_img_state, hsi_state, 
                 segmentation_result_state, overlay_preview_img, overlay_threshold_slider]
    )

    color_map_controls = [vmin_slider, vmax_slider]
    for control in color_map_controls:
        control.change(
            run_segmentation,
            inputs=[image_state, hsi_state, vmin_slider, vmax_slider],
            outputs=[result_img, segmentation_result_state, overlay_preview_img]
        )
    
    overlay_threshold_slider.change(
        update_overlay_preview,
        inputs=[image_state, segmentation_result_state, overlay_threshold_slider],
        outputs=[overlay_preview_img]
    )
    
    export_btn.click(
        export_results,
        inputs=[image_state, label_img_state, segmentation_result_state, vmin_slider, vmax_slider, overlay_threshold_slider],
        outputs=[download_files]
    )

# Launch the app
demo.launch(share=True)
