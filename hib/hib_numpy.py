import os
import torch
import numpy as np
from tqdm import tqdm
import glob

def convert_pt_to_numpy(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    subdirs = [d for d in glob.glob(os.path.join(input_dir, "*/")) if os.path.isdir(d)]

    for subdir in tqdm(subdirs, desc="Converting"):
        base_name = os.path.basename(os.path.normpath(subdir))
        target_subdir = os.path.join(output_dir, base_name)
        os.makedirs(target_subdir, exist_ok=True)

        for name in ["x", "y"]:
            pt_path = os.path.join(subdir, f"{name}.pt")
            npy_path = os.path.join(target_subdir, f"{name}.npy")
            if os.path.exists(pt_path):
                tensor = torch.load(pt_path)
                if name == "x":
                    array = tensor.permute(1, 2, 0).numpy()
                else:
                    array = tensor.numpy()
                if np.isnan(array).any():
                    raise ValueError(f"NaNs found in {pt_path}")
                np.save(npy_path, array)

        # Copy over "image.jpg" and "gtMap.jpg" if they exist
        for extra_file in ["image.jpg", "gtMap.jpg"]:
            src_path = os.path.join(subdir, extra_file)
            dst_path = os.path.join(target_subdir, extra_file)
            if os.path.exists(src_path):
                with open(src_path, "rb") as src_file, open(dst_path, "wb") as dst_file:
                    dst_file.write(src_file.read())

if __name__ == "__main__":
    input_folder = "../datasets/npj_database/collated/"
    output_folder = "../datasets/npj_databse/collated_numpy/"
    convert_pt_to_numpy(input_folder, output_folder)