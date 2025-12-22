import argparse
import os
import glob
from tqdm import tqdm
import shutil
import zipfile
import numpy as np
from scipy.interpolate import interp1d
import spectral
from spectral import settings
import json
import torch
from PIL import Image

settings.envi_support_nonlowercase_params = True
"""
Splits from original benchmark paper are available here:
https://static-content.springer.com/esm/art%3A10.1038%2Fs41698-023-00475-9/MediaObjects/41698_2023_475_MOESM1_ESM.pdf
"""

envi_memmap = {
    "1": "uint8",
    "2": "int16",
    "3": "int32",
    "4": "float32",
    "5": "float64",
    "12": "uint16",
}

envi_memmap_inv = {v: k for k, v in envi_memmap.items()}

# pf2_ga_bands
pf2_ga_bands = [
    440.50,
    444.14,
    447.78,
    455.05,
    462.33,
    465.96,
    487.79,
    498.71,
    502.34,
    505.98,
    509.62,
    556.91,
    560.55,
    567.83,
    575.10,
    586.01,
    593.29,
    596.93,
    600.57,
    604.20,
    607.84,
    615.12,
    629.67,
    636.94,
    640.58,
    644.22,
    647.86,
    651.50,
    655.13,
    658.77,
    662.41,
    666.05,
    698.79,
    706.06,
    709.70,
    713.34,
    716.98,
    720.62,
    724.25,
    731.53,
    782.46,
    804.29,
    815.20,
    862.49,
    884.32,
    887.96,
    895.23,
    902.51,
]


# included operations
op_codes = [
    "004-02",
    "005-01",
    "007-01",
    "008-01",
    "008-02",
    "010-03",
    "012-01",
    "012-02",
    "013-01",
    "014-01",
    "015-01",
    "016-01",
    "016-02",
    "016-03",
    "016-04",
    "016-05",
    "017-01",
    "018-01",
    "018-02",
    "019-01",
    "020-01",
    "021-01",
    "021-02",
    "021-05",
    "022-01",
    "022-02",
    "022-03",
    "034-01",
    "034-02",
    "034-03",
    "035-01",
    "035-02",
    "036-01",
    "036-02",
    "037-01",
    "037-02",
    "037-03",
    "037-04",
    "038-01",
    "039-01",
    "039-02",
    "040-01",
    "040-02",
    "041-01",
    "041-02",
    "042-01",
    "042-02",
    "042-03",
    "043-01",
    "043-02",
    "043-04",
    "050-01",
    "051-01",
    "053-01",
    "054-01",
    "055-01",
    "055-02",
    "056-01",
    "056-02",
    "057-01",
    "058-02",
]

# folds
fold_1 = {
    "validation": ["004", "008", "022", "039", "041"],
    "test": ["010", "016", "021", "037", "042", "054"],
}

fold_2 = {
    "validation": ["037", "041", "042", "050", "058"],
    "test": ["004", "012", "017", "022", "038", "043", "055"],
}

fold_3 = {
    "validation": ["004", "036", "043", "053", "057"],
    "test": ["005", "013", "018", "034", "039", "050", "056"],
}

fold_4 = {
    "validation": ["010", "018", "036", "050", "054"],
    "test": ["007", "014", "019", "035", "040", "051", "057"],
}

fold_5 = {
    "validation": ["010", "035", "037", "040", "050"],
    "test": ["008", "015", "020", "036", "041", "053", "058"],
}

FOLDS = [fold_1, fold_2, fold_3, fold_4, fold_5]


def find_op_zip_files(path, op):
    return glob.glob(f"{path}/**/{op}.zip", recursive=True)


def find_op_dirs(path, op):
    return glob.glob(f"{path}/{op}*/", recursive=True)


def moving_average(x, w=5):
    return np.convolve(x, np.ones(w, dtype=x.dtype), "same") / w


def resample_linear(arr, old_wv, new_wv):
    f = interp1d(old_wv, arr, kind="linear", fill_value="extrapolate")
    return f(new_wv).astype(arr.dtype)


def min_max(x, epsilon=1e-10):
    min_ = np.min(x)
    max_ = np.max(x)
    range_ = max_ - min_
    # Add epsilon to range to avoid division by zero
    return (x - min_) / (range_ + epsilon)


def save_envi(save_path, data, wavelengths):
    metadata = {
        "description": "ENVI image from HIB dataset",
        "samples": data.shape[1],  # number of columns
        "lines": data.shape[0],  # number of rows
        "bands": data.shape[2],  # number of spectral bands
        "header offset": 0,
        "file type": "ENVI Standard",
        "data type": envi_memmap_inv[data.dtype.name],
        "interleave": "bil",  # Band interleaved by line
        "byte order": 0,  # 0 means little-endian
        "wavelength units": "Nanometers",
        "wavelength": wavelengths,
    }
    spectral.envi.save_image(save_path, data, metadata=metadata, dtype=data.dtype)  # noqa E501


def load_envi_memmap(img_path, header_path):
    # https://www.nv5geospatialsoftware.com/docs/ENVIHeaderFiles.html
    img = spectral.envi.open(img_path, header_path)
    assert img.metadata["data type"] in envi_memmap.keys(), (
        f"Data type: {img.metadata['data type']}, Directory: {img_path}"
    )
    data_array = img.open_memmap(writable=True)
    return data_array, img.metadata


def find_closest_index(lst, target):
    # Get the index of the closest value to the target
    closest_index = min(range(len(lst)), key=lambda i: abs(lst[i] - target))
    return closest_index


def process2(directory):
    pbar = tqdm(os.walk(directory))
    for dirpath, _, _ in pbar:
        pbar.set_description(dirpath)
        # paths, subfolders, files
        if directory == dirpath:
            continue

        # load files and metjdata
        raw, raw_metadata = load_envi_memmap(
            os.path.join(dirpath, "raw.hdr"),
            os.path.join(dirpath, "raw"),
        )
        white, white_metadata = load_envi_memmap(
            os.path.join(dirpath, "whiteReference.hdr"),
            os.path.join(dirpath, "whiteReference"),
        )
        dark, dark_metadata = load_envi_memmap(
            os.path.join(dirpath, "darkReference.hdr"),
            os.path.join(dirpath, "darkReference"),
        )
        gt, gt_metadata = load_envi_memmap(
            os.path.join(dirpath, "gtMap.hdr"),
            os.path.join(dirpath, "gtMap"),
        )

        # convert to float32, data type should not be 5
        dtypes = [
            m["data type"]
            for m in [raw_metadata, white_metadata, dark_metadata, gt_metadata]
        ]
        for d in dtypes:
            assert d != "5", "Data should not be above float32"

        # convert
        raw = raw.astype(np.float32)
        white = white.astype(np.float32)
        dark = dark.astype(np.float32)
        gt = np.squeeze(gt).astype(np.int16)  # (H, W, 1) -> (H, W)
        calibrated = raw

        # make RGB
        wavelength = np.array(list(map(float, raw_metadata["wavelength"])))
        red_idx = find_closest_index(wavelength, 707.519)
        green_idx = find_closest_index(wavelength, 539.449)
        blue_idx = find_closest_index(wavelength, 479.06)
        pseudo_rgb = calibrated[:, :, [red_idx, green_idx, blue_idx]]
        pseudo_rgb_255 = (pseudo_rgb * 255).astype(np.uint8)
        psuedo_rgb_path = os.path.join(dirpath, "psuedo_rgb.png")
        Image.fromarray(pseudo_rgb_255).save(psuedo_rgb_path)

        # crop wavelength
        wavelengths = [float(x) for x in raw_metadata["wavelength"]]
        low = find_closest_index(wavelength, 440)
        high = find_closest_index(wavelength, 700)
        cropped_wvs = wavelengths[low:high]
        calibrated = calibrated[:, :, low:high]

        # resample to new
        resampled_wvs = np.linspace(cropped_wvs[0], cropped_wvs[-1], 27)
        resampled = np.apply_along_axis(
            resample_linear,
            axis=-1,
            arr=calibrated,
            old_wv=cropped_wvs,
            new_wv=resampled_wvs,
        )
        # min max
        save_envi(
            os.path.join(dirpath, "processed.hdr"),
            resampled,
            [str(x) for x in resampled_wvs],
        )

        # save in torch
        x_path = os.path.join(dirpath, "x.pt")
        # H, W, C
        x = torch.from_numpy(resampled).permute(2, 0, 1)
        # Check for NaNs in x
        if torch.isnan(x).any():
            raise Exception("Should not have NaNs")
        torch.save(x, x_path)
        y_path = os.path.join(dirpath, "y.pt")
        # H, W
        y = torch.from_numpy(gt)
        # Check for NaNs in y
        if torch.isnan(y).any():
            raise Exception("Should not have NaNs")
        torch.save(y, y_path)
        # white
        white_path = os.path.join(dirpath, "white.pt")
        white_tensor = torch.from_numpy(white)
        # Check for NaNs in white
        if torch.isnan(white_tensor).any():
            raise Exception("Should not have NaNs")
        torch.save(white_tensor, white_path)
        # dark
        dark_path = os.path.join(dirpath, "dark.pt")
        dark_tensor = torch.from_numpy(dark)
        # Check for NaNs in dark
        if torch.isnan(dark_tensor).any():
            raise Exception("Should not have NaNs")
        torch.save(dark_tensor, dark_path)


def process(directory):
    pbar = tqdm(os.walk(directory))
    for dirpath, _, _ in pbar:
        pbar.set_description(dirpath)
        # paths, subfolders, files
        if directory == dirpath:
            continue

        # load files and metjdata
        raw, raw_metadata = load_envi_memmap(
            os.path.join(dirpath, "raw.hdr"),
            os.path.join(dirpath, "raw"),
        )
        white, white_metadata = load_envi_memmap(
            os.path.join(dirpath, "whiteReference.hdr"),
            os.path.join(dirpath, "whiteReference"),
        )
        dark, dark_metadata = load_envi_memmap(
            os.path.join(dirpath, "darkReference.hdr"),
            os.path.join(dirpath, "darkReference"),
        )
        gt, gt_metadata = load_envi_memmap(
            os.path.join(dirpath, "gtMap.hdr"),
            os.path.join(dirpath, "gtMap"),
        )

        # convert to float32, data type should not be 5
        dtypes = [
            m["data type"]
            for m in [raw_metadata, white_metadata, dark_metadata, gt_metadata]
        ]
        for d in dtypes:
            assert d != "5", "Data should not be above float32"

        # convert
        raw = raw.astype(np.float32)
        white = white.astype(np.float32)
        dark = dark.astype(np.float32)
        gt = np.squeeze(gt).astype(np.int16)  # (H, W, 1) -> (H, W)

        # smooth raw
        smoothed_raw = np.apply_along_axis(moving_average, -1, raw)

        # calibrate ad save
        calibrated = np.clip(
            np.divide(
                np.subtract(smoothed_raw, dark), (np.subtract(white, dark) + 1e-10)
            ),
            0,
            1,
        )
        if np.isnan(calibrated).any():
            raise Exception("non nans")

        save_envi(
            os.path.join(dirpath, "calibrated.hdr"),
            calibrated,
            raw_metadata["wavelength"],
        )

        # make RGB
        wavelength = np.array(list(map(float, raw_metadata["wavelength"])))
        red_idx = find_closest_index(wavelength, 707.519)
        green_idx = find_closest_index(wavelength, 539.449)
        blue_idx = find_closest_index(wavelength, 479.06)
        pseudo_rgb = calibrated[:, :, [red_idx, green_idx, blue_idx]]
        pseudo_rgb_255 = (pseudo_rgb * 255).astype(np.uint8)
        psuedo_rgb_path = os.path.join(dirpath, "psuedo_rgb.png")
        Image.fromarray(pseudo_rgb_255).save(psuedo_rgb_path)

        # crop wavelength
        wavelengths = [float(x) for x in raw_metadata["wavelength"]]
        low, high = 55, -126
        cropped_wvs = wavelengths[low:high]
        calibrated = calibrated[:, :, low:high]

        # resample to new
        resampled_wvs = np.arange(440.499, 902, 3.61)
        resampled = np.apply_along_axis(
            resample_linear,
            axis=-1,
            arr=calibrated,
            old_wv=cropped_wvs,
            new_wv=resampled_wvs,
        )

        # min max
        min_maxed = np.apply_along_axis(min_max, -1, resampled)
        save_envi(
            os.path.join(dirpath, "processed.hdr"),
            min_maxed,
            [str(x) for x in resampled_wvs],
        )

        # save in torch
        x_path = os.path.join(dirpath, "x.pt")
        # H, W, C
        x = torch.from_numpy(min_maxed).permute(2, 0, 1)
        # Check for NaNs in x
        if torch.isnan(x).any():
            raise Exception("Should not have NaNs")
        torch.save(x, x_path)
        y_path = os.path.join(dirpath, "y.pt")
        # H, W
        y = torch.from_numpy(gt)
        # Check for NaNs in y
        if torch.isnan(y).any():
            raise Exception("Should not have NaNs")
        torch.save(y, y_path)
        # white
        white_path = os.path.join(dirpath, "white.pt")
        white_tensor = torch.from_numpy(white)
        # Check for NaNs in white
        if torch.isnan(white_tensor).any():
            raise Exception("Should not have NaNs")
        torch.save(white_tensor, white_path)
        # dark
        dark_path = os.path.join(dirpath, "dark.pt")
        dark_tensor = torch.from_numpy(dark)
        # Check for NaNs in dark
        if torch.isnan(dark_tensor).any():
            raise Exception("Should not have NaNs")
        torch.save(dark_tensor, dark_path)


if __name__ == "__main__":
    # argparse
    parser = argparse.ArgumentParser(
        prog="HIB preprocessor", description="Pre-processes the HIB data"
    )
    parser.add_argument(
        "--dataset_directory",
        help="Directory of dataset",
        default="/home/tay/Documents/datasets/npj_database",
        required=False,
    )
    parser.add_argument("--just_json", action="store_true")
    args = parser.parse_args()

    # make sure dirs exist
    assert os.path.isdir(args.dataset_directory), args.dataset_directory

    # collate paths
    collated_path = os.path.join(args.dataset_directory, "collated/")
    if not args.just_json:
        os.makedirs(collated_path, exist_ok=False)

        print("Copy over files to collated folder...")
        for op in tqdm(op_codes):
            # find all op files
            op_files = find_op_zip_files(args.dataset_directory, op)
            assert op_files
            for file in op_files:
                _, tail = os.path.split(file)
                new_path = os.path.join(collated_path, tail)
                shutil.copy(file, new_path)
                # inflate new path (unzip)
                zip_obj = zipfile.ZipFile(new_path, "r")
                zip_obj.extractall(collated_path)
                zip_obj.close()
                # delete zipfile, cleanup
                os.remove(new_path)

        print("Processing all files...")
        process(collated_path)
        # process2(collated_path)

    # ops to remove
    op_remove = ["037-04", "022-03", "034-01"]

    # fold json files
    print("Creating json folds...")
    target_dir = os.path.abspath(collated_path)
    all_dirs = glob.glob(os.path.join(target_dir, "*/"))
    for idx, fold in enumerate(FOLDS):
        # validation dirs
        validation_dirs = []
        for op in fold["validation"]:
            validation_dirs.extend(find_op_dirs(target_dir, op))
        # test dirs
        test_dirs = []
        for op in fold["test"]:
            test_dirs.extend(find_op_dirs(target_dir, op))
        # train dirs
        train_dirs = []
        for op in all_dirs:
            if (op not in validation_dirs) and (op not in test_dirs):
                train_dirs.append(op)

        # fold dict
        in_op_remove = lambda p: os.path.basename(os.path.dirname(p)) in op_remove
        train_dirs = [x for x in train_dirs if not in_op_remove(x)]
        validation_dirs = [x for x in validation_dirs if not in_op_remove(x)]
        test_dirs = [x for x in test_dirs if not in_op_remove(x)]
        all_dirs = [x for x in all_dirs if not in_op_remove(x)]

        fold_dict = {
            "train": train_dirs,
            "validation": validation_dirs,
            "test": test_dirs,
            "all": all_dirs,
        }
        # save
        save_path = os.path.join(target_dir, f"fold_{idx}.json")
        with open(save_path, "w") as f:
            json.dump(fold_dict, f)
    print("Done!")
