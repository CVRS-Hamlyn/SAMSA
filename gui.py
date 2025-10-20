import gradio as gr
import numpy as np
import torch
import cv2
import os
import matplotlib.pyplot as plt
from datetime import datetime
from PIL import Image as PILImage
from models import SAM, EqualizedSAM, SAM2, SAMSA, SAMSA2

# -------------------------
# CONFIG
# -------------------------
ASSET_FOLDER = "assets/042-02"
EXPORT_DIR = "exports"
os.makedirs(EXPORT_DIR, exist_ok=True)

# -------------------------
# LOAD SAMPLE DATA
# -------------------------
def load_sample():
    hsi = torch.load(os.path.join(ASSET_FOLDER, "x.pt"), map_location="cpu")
    rgb = cv2.cvtColor(cv2.imread(os.path.join(ASSET_FOLDER, "psuedo_rgb.png")), cv2.COLOR_BGR2RGB)
    label = cv2.cvtColor(cv2.imread(os.path.join(ASSET_FOLDER, "gtMap.jpg")), cv2.COLOR_BGR2RGB)
    return hsi, rgb, label

hsi_tensor, rgb_image, label_image = load_sample()

# -------------------------
# MODEL SELECTION
# -------------------------
MODEL_MAP = {
    "SAM": SAM,
    "EqualizedSAM": EqualizedSAM,
    "SAM2": SAM2,
    "SAMSA": SAMSA,
    "SAMSA2": SAMSA2,
}

WEIGHT_MAP = {
    "SAM": None,
    "EqualizedSAM": None,
    "SAM2": "weights/sam2-large-mix.pt",
    "SAMSA": "weights/samsa-large-mix.pt",
    "SAMSA2": "weights/samsa2-large-mix.pt",
}

current_model_name = "EqualizedSAM"

def load_model(model_name):
    model = MODEL_MAP[model_name]()
    weight_path = WEIGHT_MAP.get(model_name)
    if weight_path:
        model.load_model_from_path(weight_path)
    return model

model = load_model(current_model_name)

# -------------------------
# STATE
# -------------------------
points = []

# -------------------------
# HELPERS
# -------------------------
def create_segmentation_overlay(rgb_image, raw_map, threshold=0.5, color=(0,255,0), alpha=0.5):
    if raw_map is None:
        return rgb_image
    mask = (raw_map > threshold).astype(np.uint8) * 255
    color_mask = np.zeros_like(rgb_image)
    color_mask[mask == 255] = color
    return cv2.addWeighted(rgb_image, 1 - alpha, color_mask, alpha, 0)

def run_segmentation(hsi_tensor, rgb_image, points, model, vmin, vmax):
    if not points:
        return np.zeros_like(rgb_image), None, np.zeros_like(rgb_image)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hsi_tensor = hsi_tensor.to(device)
    rgb_pil = PILImage.fromarray(rgb_image)
    model = model.to(device)

    with torch.no_grad():
        sim = model(hsi=hsi_tensor, rgb=rgb_pil, points=points)

    raw = sim.detach().cpu().numpy()
    norm = np.clip((raw - vmin) / (vmax - vmin + 1e-8), 0, 1)
    colored = (plt.cm.magma(norm) * 255).astype(np.uint8)[:, :, :3]
    overlay = create_segmentation_overlay(rgb_image, raw)
    return colored, raw, overlay

# -------------------------
# CALLBACKS
# -------------------------
def add_point(image, vmin, vmax, threshold, evt: gr.SelectData):
    global points
    points.append((evt.index[1], evt.index[0]))  # (y, x)

    img_copy = image.copy()
    for (y, x) in points:
        cv2.circle(img_copy, (x, y), 5, (0, 0, 255), -1)

    colored, raw, overlay = run_segmentation(hsi_tensor, rgb_image, points, model, vmin, vmax)
    return img_copy, f"Selected points: {points}", colored, raw, overlay

def reset_points():
    global points
    points = []
    return rgb_image, "Points cleared.", np.zeros_like(rgb_image), None, np.zeros_like(rgb_image)

def change_model(new_model_name):
    global model, current_model_name, points
    points = []
    current_model_name = new_model_name
    model = load_model(new_model_name)
    return (
        f"✅ Loaded {new_model_name}",
        gr.update(value=rgb_image),
        gr.update(value=np.zeros_like(rgb_image))
    )

def update_overlay(threshold, raw_map):
    if raw_map is None:
        return np.zeros_like(rgb_image)
    return create_segmentation_overlay(rgb_image, raw_map, threshold)

def export_results(raw_map, vmin, vmax, threshold):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(EXPORT_DIR, timestamp)
    os.makedirs(folder, exist_ok=True)

    params = {
        "model": current_model_name,
        "points": points,
        "vmin": vmin,
        "vmax": vmax,
        "threshold": threshold,
    }

    with open(os.path.join(folder, "params.txt"), "w") as f:
        f.write(str(params))

    cv2.imwrite(os.path.join(folder, "rgb.png"), cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(folder, "label.png"), cv2.cvtColor(label_image, cv2.COLOR_RGB2BGR))

    if raw_map is not None:
        norm = np.clip((raw_map - vmin) / (vmax - vmin + 1e-8), 0, 1)
        colored = (plt.cm.magma(norm) * 255).astype(np.uint8)[:, :, :3]
        overlay = create_segmentation_overlay(rgb_image, raw_map, threshold)
        cv2.imwrite(os.path.join(folder, "colored.png"), cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(folder, "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return gr.File(value=[os.path.join(folder, f) for f in os.listdir(folder)], visible=True)

# -------------------------
# UI
# -------------------------
with gr.Blocks() as demo:
    gr.Markdown("## Hyperspectral Segmentation GUI (Single Image + Multi-Model)")

    model_dropdown = gr.Dropdown(list(MODEL_MAP.keys()), value=current_model_name, label="Select Model")
    model_status = gr.Label(f"✅ Loaded {current_model_name}")

    with gr.Row():
        with gr.Column():
            canvas = gr.Image(type="numpy", value=rgb_image, label="Input Image", height=400)
            info = gr.Label("Click to add points")
            label_img = gr.Image(type="numpy", value=label_image, label="Ground Truth")

        with gr.Column():
            result_img = gr.Image(type="numpy", label="Segmentation Result (Colormap)", height=400)
            vmin_slider = gr.Slider(0.0, 1.0, 0.0, step=0.0001, label="Vmin")
            vmax_slider = gr.Slider(0.0, 1.0, 1.0, step=0.0001, label="Vmax")

        with gr.Column():
            overlay_img = gr.Image(type="numpy", label="Segmentation Overlay", height=400)
            threshold_slider = gr.Slider(0.0, 1.0, 0.5, step=0.01, label="Overlay Threshold")
            download = gr.File(label="Exported Files", visible=False)

    segmentation_state = gr.State(None)

    # -------------------------
    # EVENTS
    # -------------------------
    model_dropdown.change(
        fn=change_model,
        inputs=[model_dropdown],
        outputs=[model_status, canvas, overlay_img]
    )

    canvas.select(
        add_point,
        inputs=[canvas, vmin_slider, vmax_slider, threshold_slider],
        outputs=[canvas, info, result_img, segmentation_state, overlay_img]
    )

    threshold_slider.change(update_overlay, inputs=[threshold_slider, segmentation_state], outputs=[overlay_img])

    reset_btn = gr.Button("Reset Points")
    export_btn = gr.Button("Export Results", variant="primary")

    reset_btn.click(reset_points, outputs=[canvas, info, result_img, segmentation_state, overlay_img])
    export_btn.click(export_results, inputs=[segmentation_state, vmin_slider, vmax_slider, threshold_slider], outputs=[download])

# Launch the app
demo.launch(share=True)
