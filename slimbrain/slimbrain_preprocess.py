import os
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict
import random
import numpy as np

# --- Config ---
random.seed(42)
np.random.seed(42)
dataset_path = "/home/tay/Documents/datasets/slimbrain/dataset"
ods_path = "/home/tay/Documents/advanced-sam/slimbrain/SLIMBRAIN database - Search.ods"
sheet_name = 0  # Or use the exact name if known
camera_column = "Camera"
patient_column = "PatientID"
id_column = "ID"
n_folds = 5

# --- Load ODS ---
print("[INFO] Loading ODS file...")
df = pd.read_excel(ods_path, engine="odf", sheet_name=sheet_name)

# --- Filter out broken entries ---
ignore_files = [
    "ID_133_CN_1_Headwall Linescan",
    "ID_135_CN_1_Headwall Linescan",
    "ID_126_CN_2_Headwall Linescan",
    "ID_129_CN_5_Ximea Snapshot",
    "ID_104_CN_2_Ximea Snapshot",
    "ID_63_CN_2_Ximea Snapshot",
    "ID_97_CN_2_Ximea Snapshot",
    "ID_111_CN_5_Ximea Snapshot"
]
initial_count = len(df)
df = df[~df["ID"].isin(ignore_files)]
filtered_count = len(df)
print(f"[INFO] Removed {initial_count - filtered_count} broken rows.")

# --- Split by camera ---
print("[INFO] Splitting by camera...")
cameras = df[camera_column].unique()
datasets = {cam: df[df[camera_column] == cam].copy() for cam in cameras}


# --- Helper function to group by patient and return sample IDs ---
def generate_folds(df, name):
    print(f"[INFO] Generating folds for dataset: {name}")
    patient_df = df[[patient_column]].drop_duplicates()
    patient_df["label"] = 0  # Dummy label for StratifiedKFold

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    folds = defaultdict(dict)

    for fold_idx, (train_val_idx, test_idx) in enumerate(
        skf.split(patient_df, patient_df["label"])
    ):
        train_val_patients = patient_df.iloc[train_val_idx][patient_column]
        test_patients = patient_df.iloc[test_idx][patient_column]

        # Split train_val into train and val
        tv_df = patient_df.iloc[train_val_idx]
        val_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_idx)
        val_train_idx, val_idx = next(val_skf.split(tv_df, tv_df["label"]))

        train_patients = tv_df.iloc[val_train_idx][patient_column]
        val_patients = tv_df.iloc[val_idx][patient_column]

        # Map patient_id to sample ID values
        train_ids = df[df[patient_column].isin(train_patients)][id_column].tolist()
        val_ids = df[df[patient_column].isin(val_patients)][id_column].tolist()
        test_ids = df[df[patient_column].isin(test_patients)][id_column].tolist()

        folds[fold_idx]["train"] = train_ids
        folds[fold_idx]["val"] = val_ids
        folds[fold_idx]["test"] = test_ids

    return folds


# --- Generate and Save Splits ---
for cam, cam_df in datasets.items():
    folds = generate_folds(cam_df, cam)
    output_path = os.path.join(dataset_path, f"{cam}_5fold.json")
    with open(output_path, "w") as f:
        json.dump(folds, f, indent=4)
    print(f"[INFO] Saved: {output_path}")
