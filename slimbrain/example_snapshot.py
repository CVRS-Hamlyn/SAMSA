#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""PreProcessedImage and GroundTruthMap manager for hyperspectral images.

AUTHOR
------------------------------------------------------------------------
Name:       Alberto Martín Pérez
Contact:    a.martinp@upm.es


SUMMARY
------------------------------------------------------------------------
The example shows how to manipulate hyperspectral `_cropped_Pre-processed.mat`
files using the `PreProcessedImage` class from the `hsi_manager.py` file.
It also shows how to compute a classification map once a model has classified
a preprocessed image. Addittionally, it loads a ground truth map and plots it.

"""

import datetime
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier  # To use Random Forest

from slimbrain_manager.data import (
    SnapshotPreProcessedCube,
    SnapshotDataset,
    SnapshotGroundTruthMap,
)
from slimbrain_manager.classification import ClassificationMap
from slimbrain_manager.base.constants import (
    PATH_LOGS,
    PATH_METRIC_PLOTS,
)


def main() -> None:
    PATH_NEMESIS_PREPROCESSED = (
        "/home/tay/Downloads/Slim_Brain_Database/Data/ID_17_CN_5_Ximea Snapshot"
    )
    PATH_NEMESIS_GTMAPS = "/home/tay/Downloads/dataverse_files/GroundTruthMaps/GroundTruthMaps_Ximea_Snapshot/GroundTruthMaps/Ximea_Snapshot/"
    PATH_NEMESIS_DATASETS = "/home/tay/Downloads/dataverse_files/Datasets/Datasets_Ximea_Snapshot/Datasets/Ximea_Snapshot/"
    # Get timestamp when the program is executed
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    patient_ids = [
        "ID000017C05",
    ]

    for patient_id in patient_ids:
        try:
            # * Load preprocessed data to classify
            patient = SnapshotPreProcessedCube(
                f"{PATH_NEMESIS_PREPROCESSED}To_be_labeled/", patient_id
            )
        except FileNotFoundError as err:
            # * Load preprocessed data to classify
            patient = SnapshotPreProcessedCube(PATH_NEMESIS_PREPROCESSED, patient_id)

        # * Save patient pseudo RGB
        patient.plot(
            title=f"Pseudo RGB of patient {patient_id}",
            show_axis=False,
            save_plot=True,
            path=PATH_METRIC_PLOTS,
            file_suffix=f"{patient_id}",
            file_format=["png"],
        )

    # * Access every property of the preprocessed image
    preProcessedImage = patient.preProcessedImage
    rgbCropped = patient.rgbCropped
    CI_cube = patient.CI_cube
    cropCoord = patient.cropCoord

    # Load dataset to train a patient
    dataset = SnapshotDataset(PATH_NEMESIS_DATASETS, patient_id)
    X = dataset.data
    y_label = dataset.label

    # Train Random Forest model
    rf = RandomForestClassifier(n_estimators=4)
    rf.fit(X=X, y=y_label)

    # Predict method needs an input array of shape (n_samples, n_features)
    pred_map = rf.predict_proba(
        X=preProcessedImage.reshape(
            (preProcessedImage.shape[0] * preProcessedImage.shape[1]),
            preProcessedImage.shape[2],
        )
    )

    # * Generate a classification map
    cls_map = ClassificationMap(
        map=pred_map,
        cube_shape=preProcessedImage.shape,
        unique_labels=np.unique(y_label),
    )

    # * Plot the map
    cls_map.plot(
        title=f"Patient {patient_id} classified with {rf.__class__.__name__}",
        show_axis=False,
        path=PATH_METRIC_PLOTS,
        file_suffix=f"{timestamp}",
        file_format=["png", "eps", "svg"],
    )

    # * Load preprocessed data to classify
    gt = SnapshotGroundTruthMap(PATH_NEMESIS_GTMAPS, patient_id)

    # * Plot the ground truth map
    gt.plot(
        title=f"Ground truth from patient {patient_id}",
        show_axis=False,
        save_plot=True,
        path=PATH_METRIC_PLOTS,
        overlay_rgb=True,
        file_suffix=f"{timestamp}",
        file_format=["png", "eps", "svg"],
    )


if __name__ == "__main__":
    main()
