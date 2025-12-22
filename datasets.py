from abc import ABC
import os
from torch.utils.data import Dataset
import torch
import numpy as np
import utils
from PIL import Image

os.environ["PATH_Tivita_HeiPorSPECTRAL"] = "/media/tay/alfie_hdd/datasets/HeiPorSPECTRAL"
from htc import DatasetImage, DataPath, Config, settings_atlas
from msi import msi_codes
import re

# slimbrain
from slimbrain_manager.data import SnapshotPreProcessedCube, SnapshotGroundTruthMap
from slimbrain_manager.data import LinescanPreProcessedCube, LinescanGroundTruthMap
from slimbrain_manager.base.constants import HSI_LABEL_INFO, HEADWALL_VNIR_WAVELENGHTS

# Create a set to collect unique label4Class entries
slimbrain_class_info = {}
for item in HSI_LABEL_INFO.values():
    key = item["label4Class"]
    if key not in slimbrain_class_info:
        slimbrain_class_info[key] = {"name": item["Class"], "color": item["Color"]}
slimbrain_label_map = {int(k): v["label4Class"] for k, v in HSI_LABEL_INFO.items()}


class BaseDataset(ABC):
    num_classes: int
    ignore_classes: list

    def prepare(self):
        raise NotImplementedError()

    def class_label_to_name(self, idx: int):
        raise NotImplementedError()

    def class_label_to_color(self, idx: int):
        raise NotImplementedError()


class HibDataset(Dataset, BaseDataset):
    def __init__(
        self,
        json_path,
        stage="train",
        transform=None,
        return_rgb=True,
        return_label_rgb=True,
    ):
        # dataset params
        self.num_classes = 5
        self.classes = list(range(self.num_classes))
        self.ignore_classes = [0]
        self.stage = stage
        self.paths = utils.load_json(json_path)[self.stage]
        self.transform = transform
        self.return_rgb = return_rgb
        self.return_label_rgb = return_label_rgb
        self.color_map = {
            0: [1.0, 1.0, 1.0],
            1: [0.0, 1.0, 0.0],
            2: [1.0, 0.0, 0.0],
            3: [0.0, 0.0, 1.0],
            4: [0.0, 0.0, 0.0],
        }
        self.label_map = {
            0: "Ignore",
            1: "Healthy",
            2: "Tumour",
            3: "Vascular",
            4: "Background",
        }

    def prepare(self):
        pass

    def class_label_to_name(self, idx: int):
        return self.label_map[idx]

    def class_label_to_color(self, idx: int):
        return self.color_map[idx]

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

        if self.return_label_rgb:
            label_path = os.path.join(selected_dir, "gtMap.jpg")
            label_rgb = np.array(Image.open(label_path).convert("RGB"))
        else:
            label_rgb = None

        # Check for NaNs in x
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise Exception("Should not have NaNs")

        # transform
        if self.transform:
            x, rgb, y, label_rgb = self.transform(
                x, rgb, y, label_rgb, stage=self.stage
            )

        return x, {"label": y, "path": selected_dir, "rgb": rgb, "label_rgb": label_rgb}


class SlimbrainHeadwallLinescan(Dataset, BaseDataset):
    def __init__(self, dataset_root, folder_paths, stage="train", transform=None):
        # dataset params
        self.folder_paths = folder_paths[stage]
        self.paths = [os.path.join(dataset_root, x) for x in self.folder_paths]
        self.num_classes = len(slimbrain_class_info)
        self.classes = {k: v["name"] for k, v in slimbrain_class_info.items()}
        self.color_map = {k: v["color"] for k, v in slimbrain_class_info.items()}
        self.ignore_classes = [0]
        self.stage = stage
        self.transform = transform
        self.map_func = np.vectorize(
            lambda x: slimbrain_label_map.get(x, 0)
        )  # default to 0 if missing
        self.class_label_to_name_map = {
            k: v["name"] for k, v in slimbrain_class_info.items()
        }
        self.class_label_to_color_map = {
            k: v["color"] for k, v in slimbrain_class_info.items()
        }

    def prepare(self):
        pass

    def class_label_to_name(self, idx: int):
        return self.class_label_to_name_map[idx]

    def class_label_to_color(self, idx: int):
        return self.class_label_to_color_map[idx]

    def label_to_rgb(self, label_map, color_map):
        color_array = np.array(
            [color_map[i] for i in range(len(color_map))], dtype=np.uint8
        )
        return color_array[label_map]

    def __len__(self):
        return len(self.paths)

    def get_headwall_dataset_id(self, folder_path):
        """
        Finds a single file containing '_dataset' (e.g. '_VNIR_dataset') and extracts the ID.

        Args:
            folder_path (str): Path to the folder.

        Returns:
            str: Extracted ID.

        Raises:
            ValueError: If zero or multiple matching files are found.
        """
        pattern = re.compile(r"^(ID[0-9A-Za-z]+)_[A-Z]+_dataset")
        matches = []

        for filename in os.listdir(folder_path):
            match = pattern.match(filename)
            if match:
                matches.append(match.group(1))

        if len(matches) == 0:
            raise ValueError("No file matching '*_BAND_dataset' pattern found.")
        elif len(matches) > 1:
            raise ValueError("Multiple files matching '*_BAND_dataset' pattern found.")

        return matches[0]

    def __getitem__(self, index):
        # get directory
        selected_dir = self.paths[index]

        # get id
        id = self.get_headwall_dataset_id(selected_dir)

        # load
        patient = LinescanPreProcessedCube(selected_dir, id)
        gt = LinescanGroundTruthMap(selected_dir, id)
        preProcessed = patient.preProcessedImage
        groundTruth = self.map_func(gt.groundTruthMap)
        psuedo_rgb = patient.rgbCropped

        # load
        x = torch.tensor(preProcessed)
        x = x.permute(2, 0, 1)  # c, h, w
        y = torch.tensor(groundTruth)

        label_rgb = self.label_to_rgb(groundTruth, self.color_map)

        # Check for NaNs in x
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise Exception("Should not have NaNs")

        # transform
        if self.transform:
            x, psuedo_rgb, y, label_rgb = self.transform(
                x, psuedo_rgb, y, label_rgb, stage=self.stage
            )
        
        # dataset corrections (from author of slimbrain)
        # Only crop if rgb is exactly 1 pixel larger in both dimensions
        if psuedo_rgb.shape[0] == x.shape[1] + 1 and psuedo_rgb.shape[1] == x.shape[2] + 1:
            psuedo_rgb = psuedo_rgb[:-1, :-1]

        # Same for label_rgb
        if label_rgb.shape[0] == x.shape[1] + 1 and label_rgb.shape[1] == x.shape[2] + 1:
            label_rgb = label_rgb[:-1, :-1]
        

        return x, {
            "label": y,
            "path": selected_dir,
            "rgb": psuedo_rgb,
            "label_rgb": label_rgb,
        }


class SlimbrainXimeaSnapshot(Dataset, BaseDataset):
    def __init__(self, dataset_root, folder_paths, stage="train", transform=None):
        # dataset params
        self.folder_paths = folder_paths[stage]
        self.paths = [os.path.join(dataset_root, x) for x in self.folder_paths]
        self.num_classes = len(slimbrain_class_info)
        self.classes = {k: v["name"] for k, v in slimbrain_class_info.items()}
        self.color_map = {k: v["color"] for k, v in slimbrain_class_info.items()}
        self.ignore_classes = [0]
        self.stage = stage
        self.transform = transform
        self.map_func = np.vectorize(
            lambda x: slimbrain_label_map.get(x, 0)
        )  # default to 0 if missing
        self.class_label_to_name_map = {
            k: v["name"] for k, v in slimbrain_class_info.items()
        }
        self.class_label_to_color_map = {
            k: v["color"] for k, v in slimbrain_class_info.items()
        }

    def prepare(self):
        pass

    def class_label_to_name(self, idx: int):
        return self.class_label_to_name_map[idx]

    def class_label_to_color(self, idx: int):
        return self.class_label_to_color_map[idx]

    def label_to_rgb(self, label_map, color_map):
        color_array = np.array(
            [color_map[i] for i in range(len(color_map))], dtype=np.uint8
        )
        return color_array[label_map]

    def __len__(self):
        return len(self.paths)

    def get_single_dataset_id(self, folder_path):
        """
        Find the single file ending with _dataset.mat in the folder and extract the ID.

        Args:
            folder_path (str): Path to the folder to search.

        Returns:
            str: ID extracted from the filename.

        Raises:
            ValueError: If no matching file or multiple matching files are found.
        """
        pattern = re.compile(r"^(ID[0-9A-Za-z]+)_dataset\.mat$")
        matches = []

        for filename in os.listdir(folder_path):
            match = pattern.match(filename)
            if match:
                matches.append(match.group(1))

        if len(matches) == 0:
            raise ValueError("No file matching *_dataset.mat found in the folder.")
        elif len(matches) > 1:
            raise ValueError(
                "Multiple files matching *_dataset.mat found in the folder."
            )

        return matches[0]

    def __getitem__(self, index):
        # get directory
        selected_dir = self.paths[index]

        # get id
        id = self.get_single_dataset_id(selected_dir)

        # load
        patient = SnapshotPreProcessedCube(selected_dir, id)
        gt = SnapshotGroundTruthMap(selected_dir, id)
        preProcessed = patient.preProcessedImage
        groundTruth = self.map_func(gt.groundTruthMap)
        psuedo_rgb = patient.rgbCropped

        # load
        x = torch.tensor(preProcessed)
        x = x.permute(2, 0, 1)  # c, h, w
        y = torch.tensor(groundTruth)

        label_rgb = self.label_to_rgb(groundTruth, self.color_map)

        # Check for NaNs in x
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise Exception("Should not have NaNs")

        # transform
        if self.transform:
            x, psuedo_rgb, y, label_rgb = self.transform(
                x, psuedo_rgb, y, label_rgb, stage=self.stage
            )
        
        # dataset corrections (from author of slimbrain)
        # Only crop if rgb is exactly 1 pixel larger in both dimensions
        if psuedo_rgb.shape[0] == x.shape[1] + 1 and psuedo_rgb.shape[1] == x.shape[2] + 1:
            psuedo_rgb = psuedo_rgb[:-1, :-1]

        # Same for label_rgb
        if label_rgb.shape[0] == x.shape[1] + 1 and label_rgb.shape[1] == x.shape[2] + 1:
            label_rgb = label_rgb[:-1, :-1]

        return x, {
            "label": y,
            "path": selected_dir,
            "rgb": psuedo_rgb,
            "label_rgb": label_rgb,
        }


class MsiDataset(Dataset, BaseDataset):
    def __init__(self, paths, stage="train", transform=None):
        # dataset params
        self.num_classes = 5
        self.classes = list(range(self.num_classes))
        self.ignore_classes = [0]
        self.stage = stage
        self.paths = paths[self.stage]
        self.transform = transform
        self.color_map = {
            k: (x / 255 for x in v) for k, v in msi_codes.color_mapping.items()
        }

    def prepare(self):
        pass

    def class_label_to_name(self, idx: int):
        return msi_codes.index_to_label[idx]

    def class_label_to_color(self, idx: int):
        return self.color_map[idx]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # get directory
        selected_dir = self.paths[index]

        # x, y torch
        x = torch.load(os.path.join(selected_dir, "x.pt"), weights_only=True)
        y = torch.load(os.path.join(selected_dir, "y.pt"), weights_only=True)

        # rgb
        # rgb_path = os.path.join(selected_dir, "rgb.jpg")
        # psuedo_rgb = np.array(Image.open(rgb_path).convert("RGB"))

        # psuedo rgb
        pseudo_rgb_path = os.path.join(selected_dir, "psuedo_rgb.png")
        psuedo_rgb = np.array(Image.open(pseudo_rgb_path).convert("RGB"))

        label_path = os.path.join(selected_dir, "segmentation_rgb.png")
        label_rgb = np.array(Image.open(label_path).convert("RGB"))

        # Check for NaNs in x
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise Exception("Should not have NaNs")

        # transform
        if self.transform:
            x, psuedo_rgb, y, label_rgb = self.transform(
                x, psuedo_rgb, y, label_rgb, stage=self.stage
            )

        return x, {
            "label": y,
            "path": selected_dir,
            "rgb": psuedo_rgb,
            "label_rgb": label_rgb,
        }


class HeiporDataset(DatasetImage, BaseDataset):
    def __init__(
        self,
        fold_num,
        stage="train",
        transform=None,
        fold_path="heipor/pigs_5folds.json",
    ):
        # transform
        self.transform = transform
        # useful info
        self.classes = settings_atlas.label_mapping.label_indices()
        self.classes.append(100)
        self.num_classes = len(self.classes)
        self.ignore_classes = [100]
        # all folds
        folds = utils.load_json(fold_path)
        self.stage = stage
        # choose fold
        fold = folds[fold_num]
        # choose stage (get paths)
        if self.stage == "train":
            train = True
            paths = [DataPath.from_image_name(x) for x in fold["train"]["image_names"]]
        elif self.stage == "val":
            paths = [DataPath.from_image_name(x) for x in fold["val"]["image_names"]]
            train = False
        elif self.stage == "test":
            train = False
            paths = [DataPath.from_image_name(x) for x in fold["test"]["image_names"]]

        self.data_config = Config(
            {
                "input/n_channels": 100,
                "input/preprocessing": "L1",
                "input/annotation_name": [
                    "polygon#annotator1",
                    "polygon#annotator2",
                    "polygon#annotator3",
                ],
                "input/merge_annotations": "union",
                "label_mapping": settings_atlas.label_mapping,
            }
        )
        super().__init__(paths, train=train, config=self.data_config)

    def class_label_to_name(self, idx: int):
        return settings_atlas.label_mapping.index_to_name(idx)

    def class_label_to_color(self, idx: int):
        return settings_atlas.label_mapping.index_to_color(idx)

    def label_map_to_rgb(self, label_map: np.ndarray, label_to_hex_fn) -> np.ndarray:
        """Convert a 2D label map to a 3D RGB image using a label-to-hex color mapping function.

        Args:
            label_map (np.ndarray): 2D array of shape [H, W] containing integer labels
            label_to_hex_fn (callable): Function that takes a label index and returns a hex color string

        Returns:
            np.ndarray: RGB image of shape [H, W, 3] with values 0-255
        """
        # Get image dimensions
        H, W = label_map.shape

        # Initialize output RGB image
        rgb_image = np.zeros((H, W, 3), dtype=np.uint8)

        # Get unique labels
        unique_labels = np.unique(label_map)

        # Create color mapping dictionary
        color_map = {
            label: self.hex_to_rgb(label_to_hex_fn(label)) for label in unique_labels
        }

        # Assign colors to each pixel based on its label
        for curr_label in unique_labels:
            mask = label_map == curr_label
            rgb_image[mask] = color_map[curr_label]

        return rgb_image

    def hex_to_rgb(self, hex_color: str) -> np.ndarray:
        """Convert hexadecimal color string to RGB array.

        Args:
            hex_color (str): Hexadecimal color string (e.g., '#FF0000' or 'FF0000')

        Returns:
            np.ndarray: RGB array with shape (3,) containing values 0-255
        """
        # Remove '#' if present
        hex_color = hex_color.lstrip("#")

        # Convert hex to RGB values
        rgb = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
        return np.array(rgb, dtype=np.uint8)

    def __getitem__(self, index, start_pointers=None):
        sample = self.read_experiment(self.paths[index], start_pointers=start_pointers)
        sample["image_index"] = index

        # Load the RGB image via the dataset so that potential transformations may be applied
        config_rgb = Config({"input/n_channels": 3, "input/no_labels": True})
        if "label_mapping" in self.config:
            config_rgb["label_mapping"] = self.config["label_mapping"]
        sample_rgb = DatasetImage([self.paths[index]], train=False, config=config_rgb)[
            0
        ]

        sample["features_rgb"] = sample_rgb["features"]
        for domain in self.target_domains:
            sample[domain] = self.domain_mapper[domain].domain_index(
                sample["image_name"]
            )

        x = sample["features"]  # h, w, c
        x = x.permute(2, 0, 1)  # c, h, w
        label = sample["labels"]
        label_rgb = self.label_map_to_rgb(
            label.numpy(), settings_atlas.label_mapping.index_to_color
        )
        label = label
        # Scale to [0, 255] and make PIL
        rgb = (
            (sample["features_rgb"] * 255).numpy().astype(np.uint8)
        )  # h, w, c (tensor) -> (np)

        if self.transform:
            x, rgb, label, label_rgb = self.transform(
                x, rgb, label, label_rgb, stage=self.stage
            )

        output_map = {"label": label, "rgb": rgb, "label_rgb": label_rgb}
        return x, output_map


class MsiHibCombinedDataset(Dataset, BaseDataset):
    def __init__(self, hib_json_path, msi_path, stage="train", transform=None):
        super().__init__()
        # here we combine the labels of both dataset, wehre possible
        self.num_classes = 5
        self.classes = list(range(self.num_classes))
        self.ignore_classes = [0]
        self.stage = stage
        self.transform = transform
        self.color_map = {
            0: [1.0, 1.0, 1.0],
            1: [0.0, 1.0, 0.0],
            2: [1.0, 0.0, 0.0],
            3: [0.0, 0.0, 1.0],
            4: [0.0, 0.0, 0.0],
        }
        self.label_map = {
            0: "Ignore",
            1: "Healthy",
            2: "Tumour",
            3: "Vascular",
            4: "Background",
        }
        self.msi_to_hib_class_mapping = {
            "msi": {  # MSI           HIB
                0: 0,  # Unlabelled -> Ignore
                1: 3,  # Vascular -> Vascular
                2: 1,  # Healthy -> Healthy
                3: 2,  # Tumour -> Tumour
            }
        }

        # hib paths
        if self.stage == "val":
            hib_stage = "validation"
        else:
            hib_stage = self.stage
        if stage == "test_hib":
            hib_paths = utils.load_json(hib_json_path)["test"]
            msi_paths = None
        elif stage == "test_msi":
            msi_paths = msi_path["test"]
            hib_paths = None
        else:
            # hib
            hib_paths = utils.load_json(hib_json_path)[hib_stage]
            # msi paths
            msi_paths = msi_path[self.stage]
        # Create combined paths with source information
        self.paths = []
        if hib_paths:
            for path in hib_paths:
                self.paths.append({"path": path, "source": "hib"})

        if msi_paths:
            for path in msi_paths:
                self.paths.append({"path": path, "source": "msi"})

    def class_label_to_name(self, idx: int):
        return self.label_map[idx]

    def class_label_to_color(self, idx: int):
        return self.color_map[idx]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # Get path and source information
        path_info = self.paths[index]
        selected_dir = path_info["path"]
        source = path_info["source"]

        # Load data
        x = torch.load(os.path.join(selected_dir, "x.pt"), weights_only=True)
        y = torch.load(os.path.join(selected_dir, "y.pt"), weights_only=True)

        # Load RGB images
        if source == "hib":
            rgb_path = os.path.join(selected_dir, "psuedo_rgb.png")
            label_path = os.path.join(selected_dir, "gtMap.jpg")
        else:  # msi
            rgb_path = os.path.join(selected_dir, "psuedo_rgb.png")
            label_path = os.path.join(selected_dir, "segmentation_rgb.png")
            # Remap MSI labels to HIB labels
            y = self._remap_msi_labels(y)

        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        label_rgb = np.array(Image.open(label_path).convert("RGB"))

        # Check for NaNs
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise Exception("Should not have NaNs")

        # Apply transforms
        if self.transform:
            x, rgb, y, label_rgb = self.transform(
                x, rgb, y, label_rgb, stage=self.stage
            )

        return x, {
            "label": y,
            "path": selected_dir,
            "rgb": rgb,
            "label_rgb": label_rgb,
            "source": source,
        }

    def _remap_msi_labels(self, y):
        """Remap MSI labels to HIB label space"""
        mapping = self.msi_to_hib_class_mapping["msi"]
        y_flat = y.flatten()
        y_mapped = torch.tensor(
            [mapping[int(label)] for label in y_flat], dtype=y.dtype
        )
        return y_mapped.reshape(y.shape)


# if __name__ == "__main__":
# HIB
# json_path = "../datasets/npj_database/collated/fold_2.json"
# dataset = HibDataset(json_path)

# Heipor
# paths = []
# for i in range(2):
# dataset = HeiporDataset(stage="test", transform=None, fold_num=i)
# paths.append(dataset.paths)

# print(paths[0]==paths[1])
# msi
# json_path = "../datasets/Registered data/collated/folds.json"
# fold_paths = utils.load_json(json_path)
# dataset = MsiDataset(fold_paths["fold_0"], stage="test")
