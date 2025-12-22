import torch
import sys
sys.path.append("/home/tay/Documents/segment-anything")
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


sam_2_predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
sam_2_auto_predictor = SAM2AutomaticMaskGenerator.from_pretrained("facebook/sam2.1-hiera-large")

def get_sam2_image_predictor():
    model = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    return model
