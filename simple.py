import torch
import numpy as np
from PIL import Image

from models import SAM, EqualizedSAM, SAM2, SAMSA, SAMSA2

if __name__ == "__main__":
    # image shape
    H, W, C = 256, 256, 128
    # fake hsi and rgb 
    hsi = torch.randn((H, W, C)).to("cuda")
    rgb = Image.fromarray(np.random.randint(1, 255, (H, W, 3), dtype=np.uint8))
    points = [(20, 20), (40, 40)]

    # predict
    for model_fn in [SAM, EqualizedSAM, SAM2, SAMSA, SAMSA2]:
        model = model_fn()
        sim = model(hsi=hsi, rgb=rgb, points=points)
