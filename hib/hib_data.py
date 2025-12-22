import torch
import os
from utils import load_json
from PIL import Image
import numpy as np


class HibDataset(torch.utils.data.Dataset):
    def __init__(self, json_path, stage="train", transform=None, return_rgb=False):  # noqa E501
        super().__init__()
        # set stage
        self.stage = stage

        # open json file
        self.paths = load_json(json_path)[self.stage]

        # transforms
        self.transform = transform

        # num_classes
        self.num_classes = 5

        # return rgb
        self.return_rgb = return_rgb

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # get directory
        selected_dir = self.paths[index]

        # x, y torch
        x = torch.load(os.path.join(selected_dir, "x.pt"), weights_only=True)
        y = torch.load(os.path.join(selected_dir, "y.pt"), weights_only=True)

        # rgb
        if self.return_rgb:
            rgb_path = os.path.join(selected_dir, "psuedo_rgb.png")
            rgb = np.array(Image.open(rgb_path).convert("RGB"))
        else:
            rgb = None

        # Check for NaNs in x
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise Exception("Should not have NaNs")

        # transform
        if self.transform:
            x, y = self.transform(x, y)

        return x, {"label": y, "path": selected_dir, "rgb": rgb}


def no_collate(batch):
    # Custom collate function for variable-sized x
    xs, ys = zip(*batch)
    xs = list(xs)
    ys_dict = {
        "label": [y["label"] for y in ys],
        "path": [y["path"] for y in ys],
    }  # noqa E501
    return xs, ys_dict


# color map
COLOR_MAP = {
    0: np.array([255, 255, 255]),
    1: np.array([0, 255, 0]),
    2: np.array([255, 0, 0]),
    3: np.array([0, 0, 255]),
    4: np.array([0, 0, 0]),
}
# Convert the list of numpy arrays to a single numpy array, then to a tensor
color_map_array = np.array([COLOR_MAP[i] for i in range(len(COLOR_MAP))])
color_map_tensor = torch.tensor(color_map_array)


# label map
LABEL_MAP = {
    0: "Unlaballed",
    1: "Normal",
    2: "Tumor",
    3: "Hypervascularized",
    4: "Background",
}


def segmentation_to_rgb(segmentation_output, color_map=COLOR_MAP):
    # Ensure the segmentation output is a NumPy array for easier indexing
    if isinstance(segmentation_output, torch.Tensor):
        segmentation_output = segmentation_output.cpu().numpy()

    # Get the dimensions
    H, W = segmentation_output.shape

    # Initialize an empty RGB image
    rgb_image = np.zeros((H, W, 3), dtype=np.uint8)

    # Apply the color mapping
    for class_id, color in color_map.items():
        rgb_image[segmentation_output == class_id] = color

    return rgb_image


if __name__ == "__main__":
    # torch data
    json_path = "../datasets/npj_database/collated/fold_2.json"
    dataset = HibDataset(json_path)
    print(dataset[0])
    print(len(dataset))
