from med_sam_adapter import build
import torch
import os
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
import random


def run_forward(net, img, points, resize_size):
    """ 
    Expects: Net Medical SAM Adapter
    Image: Torch.tensor (C, H, W)
    Points: [(x, y)] (matplotlib x y)
    """
    # okay we have a 0-255 tensor so we must convert to float
    img = img.to(torch.float32).unsqueeze(0) # [1, C, H, W]
    _, _, orig_h, orig_w = img.size()

    # pre-process img
    # Resize image tensor to (self.resize_size, self.resize_size)
    img = F.interpolate(img, size=(resize_size, resize_size), mode='bilinear', align_corners=False)
    img = net.preprocess(img)  # [1, C, H, W]

    # Convert (i, j) → (x, y)
    point_coords = torch.tensor([[x, y] for x, y in points], dtype=torch.float32, device=net.device)  # [N, 2]
    point_labels = torch.ones(len(point_coords), dtype=torch.float32, device=net.device)              # [N]
    # Scale point coordinates to match resized image
    scale_x = resize_size / orig_w
    scale_y = resize_size / orig_h
    point_coords[:, 0] *= scale_x  # scale x
    point_coords[:, 1] *= scale_y  # scale y
    point_coords = point_coords.unsqueeze(0) # [1, N, 2]
    point_labels = point_labels.unsqueeze(0)  # [1, N]

    # pt
    pt = (point_coords, point_labels)

    # run inference no grad
    image_embeddings = net.image_encoder(img)
    sparse_embeddings, dense_embeddings = net.prompt_encoder(
        points=pt,
        boxes=None,
        masks=None,
    )
    # Decode masks
    low_res_masks, iou_predictions = net.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=net.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=True,
    )
    
    # Resize to original image resolution
    pred = F.interpolate(low_res_masks, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    # Pick best prediction
    best_idx = torch.argmax(iou_predictions, dim=0).item()
    pred = pred[0, best_idx]  # [H, W]

    return pred


# first thing we do is load sam adapter
args = build.parse_args()
args.sam_ckpt = "med_sam_adapter/checkpoint/sam_vit_b_01ec64.pth" # wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
args.updated_weights_ckpt = "med_sam_adapter/checkpoint/Surgical_Instrument_Video_SAM_1024.pth" # wget https://huggingface.co/KidsWithTokens/Medical-Adapter-Zoo/resolve/main/Surgical_Instrument_Video_SAM_1024.pth
net = build.get_medsamadapter(args)
net.eval()

with open(args.sam_ckpt, "rb") as f:
    state_dict = torch.load(f)
    new_state_dict = {k: v for k, v in state_dict.items() if k in net.state_dict() and net.state_dict()[k].shape == v.shape}
    net.load_state_dict(new_state_dict, strict = False)

# load task-specific adapter
adapter_path = args.updated_weights_ckpt
checkpoint_file = os.path.join(adapter_path)
assert os.path.exists(checkpoint_file)
loc = 'cuda:{}'.format(args.gpu_device)
checkpoint = torch.load(checkpoint_file, map_location=loc)
state_dict = checkpoint['state_dict']
new_state_dict = state_dict
net.load_state_dict(new_state_dict,strict = False)

# freeze everything but adapter for training
for n, value in net.image_encoder.named_parameters(): 
    if "Adapter" not in n:
        value.requires_grad = False
    else:
        value.requires_grad = True


# load RGB
rgb = np.array(Image.open("tmp/endo1.png").convert("RGB"))
# Generate random point within image boundaries
height, width, _ = rgb.shape
random_x = random.randint(0, width - 1)
random_y = random.randint(0, height - 1)

# run inference
net.eval().to("cuda")
# convert np array to tensor
img_tensor = torch.tensor(np.asarray(rgb)).permute(2, 0, 1).to("cuda") # C, H, W

# predict
with torch.no_grad():
    logits = run_forward(net, img_tensor, [(random_x, random_y)], args.image_size).cpu()

# Show RGB image with random point
fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3)
ax1.imshow(rgb)
ax1.scatter(random_x, random_y, color='red', s=50, marker='x')  # Mark random point
ax1.axis(False)
ax2.imshow(torch.sigmoid(logits))
ax2.axis(False)
ax3.imshow(logits>0)
ax3.axis(False)
plt.savefig("tmp/test_adapter.png")
