from pathlib import Path
from datasets import SlimbrainHeadwallLinescan, SlimbrainXimeaSnapshot
import torch

folder_path = Path("/home/tay/Documents/datasets/slimbrain/dataset/")
folders = [f for f in folder_path.iterdir() if f.is_dir()]

# Case-insensitive match
ximea_files = [f.name for f in folders if "ximea" in f.name.lower()]
headwall_files = [f.name for f in folders if "headwall" in f.name.lower()]
ignore_files = [
    "ID_133_CN_1_Headwall Linescan",
    "ID_135_CN_1_Headwall Linescan",
    "ID_126_CN_2_Headwall Linescan",
    "ID_129_CN_5_Ximea Snapshot",
    "ID_104_CN_2_Ximea Snapshot",
    "ID_63_CN_2_Ximea Snapshot"
]
ignore_set = set(ignore_files)

ximea_files = [f.name for f in folders if "ximea" in f.name.lower() and f.name not in ignore_set]
headwall_files = [f.name for f in folders if "headwall" in f.name.lower() and f.name not in ignore_set]

head_wall = {"train": headwall_files}
ximea = {"train": ximea_files}

headwall_dataset = SlimbrainHeadwallLinescan(
    dataset_root="/home/tay/Documents/datasets/slimbrain/dataset/",
    folder_paths=head_wall,
)

ximea_dataset = SlimbrainXimeaSnapshot(
    dataset_root="/home/tay/Documents/datasets/slimbrain/dataset/",
    folder_paths=ximea,
)


def validate_dataset(dataset, name):
    print(f"\n🔍 Validating {name} dataset...\n")

    for idx in range(len(dataset)):
        try:
            x, meta = dataset[idx]
            y = meta["label"]
            rgb = meta["rgb"]
            label_rgb = meta["label_rgb"]
            path = meta.get("path", f"Sample {idx}")

            # Only crop if rgb is exactly 1 pixel larger in both dimensions
            if rgb.shape[0] == x.shape[1] + 1 and rgb.shape[1] == x.shape[2] + 1:
                rgb = rgb[:-1, :-1]

            # Same for label_rgb
            if label_rgb.shape[0] == x.shape[1] + 1 and label_rgb.shape[1] == x.shape[2] + 1:
                label_rgb = label_rgb[:-1, :-1]

            errors = []

            # Shape checks
            if x.ndim != 3:
                errors.append(f"x not 3D: {x.shape}")
            else:
                C, H, W = x.shape

                if y.ndim != 2:
                    errors.append(f"y not 2D: {tuple(y.shape)}")

                if y.shape != (H, W):
                    errors.append(f"y shape {tuple(y.shape)} != x spatial {(H, W)}")

                # Independent condition for checking label diversity
                unique_labels = torch.unique(y)
                non_zero_labels = unique_labels[unique_labels != 0]
                if len(non_zero_labels) == 1:
                    errors.append(f"y contains only zero and one label: {non_zero_labels.item()}")

                if rgb.ndim != 3 or rgb.shape[2] != 3:
                    errors.append(f"rgb not HWC with 3 channels: {rgb.shape}")

                if rgb.shape[:2] != (H, W):
                    errors.append(f"rgb spatial {rgb.shape[:2]} != x spatial {(H, W)}")

                if label_rgb.ndim != 3 or label_rgb.shape[2] != 3:
                    errors.append(f"label_rgb not HWC with 3 channels: {label_rgb.shape}")
                if label_rgb.shape[:2] != (H, W):
                    errors.append(f"label_rgb spatial {label_rgb.shape[:2]} != x spatial {(H, W)}")

            if errors:
                print(f"❌ {path}:")
                for err in errors:
                    print(f"   - {err}")
            else:
                print(f"✅ {path}")

        except Exception as e:
            print(f"❌ Error at sample {idx} in {name}: {e}")

    print(f"\n✅ Done validating {name} dataset.\n")


# Run validation
validate_dataset(headwall_dataset, "Headwall")
validate_dataset(ximea_dataset, "Ximea")
