import random
import numpy as np
import torch
import yaml
import spectral
import json
import requests


def request_save_bytes(url: str, save_path: str):
    # download and save content from url
    try:
        # Send a GET request to the URL
        response = requests.get(url)

        # Check if the request was successful
        response.raise_for_status()

        # Write the content to a file
        with open(save_path, "wb") as file:
            file.write(response.content)

        print(f"File saved successfully to {save_path}")
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")


envi_memmap = {
    "1": "uint8",
    "2": "int16",
    "3": "int32",
    "4": "float32",
    "5": "float64",
    "12": "uint16",
}


def load_envi_memmap(img_path: str, header_path: str):
    # https://www.nv5geospatialsoftware.com/docs/ENVIHeaderFiles.html
    img = spectral.envi.open(img_path, header_path)
    assert img.metadata["data type"] in envi_memmap.keys(), (
        f"Data type: {img.metadata['data type']}, Directory: {img_path}"
    )
    data_array = img.open_memmap(writable=True)
    return data_array, img.metadata


def seed_everything(seed: int):
    """Seed everything to be deterministic"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # If you are using CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # For cuDNN (NVIDIA's Deep Neural Network library)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_yaml(config_path: str):
    """Simple load yaml"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_json(path: str):
    with open(path, "r") as f:
        data = json.loads(f.read())
    return data
