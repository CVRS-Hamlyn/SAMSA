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

from slimbrain_manager.base.constants import (
    PATH_METRIC_PLOTS,
    PATH_NEMESIS_VNIR_GTMAPS,
    PATH_NEMESIS_VNIR_PREPROCESSED,
)
from slimbrain_manager.data.preprocessed import LinescanPreProcessedCube
from slimbrain_manager.utils import get_files_from_path


def main() -> None:
    # patient_ids = [
    #     "ID0118C01",
    # ]
    # processed_path = PATH_NEMESIS_VNIR_PREPROCESSED
    processed_path = f"{PATH_NEMESIS_VNIR_PREPROCESSED}/To_be_labeled/"

    print(processed_path)
    # This gets all patient IDs from specific path
    patient_ids = get_files_from_path(processed_path, file_format="mat")
    patient_ids = [
        patient_id.split("VNIRimages")[-1].split("_cropped_Pre-processed")[0]
        for patient_id in patient_ids
    ]

    for patient_id in patient_ids:
        patient = LinescanPreProcessedCube(processed_path, patient_id)
        print(f"\t{patient_id} - {patient.preProcessedImage.shape}")

        # try:
        #     # * Load preprocessed data to classify
        #     patient = VNIRPreProcessedCube(f"{PATH_NEMESIS_VNIR_PREPROCESSED}/To_be_labeled/", patient_id)
        # except FileNotFoundError as err:
        #     # * Load preprocessed data to classify
        #     patient = VNIRPreProcessedCube(PATH_NEMESIS_VNIR_PREPROCESSED, patient_id)

        # * Save patient pseudo RGB
        # patient.plot(
        #     title=f"Pseudo RGB of patient {patient_id}",
        #     show_axis=False,
        #     save_plot=True,
        #     path_=PATH_METRIC_PLOTS,
        #     file_suffix=f"{patient_id}",
        #     file_format=["png"],
        # )

    # * Access every property of the preprocessed image
    preProcessedImage = patient.preProcessedImage
    rgbCropped = patient.rgbCropped
    CI_cube = patient.CI_cube
    cropCoord = patient.cropCoord


if __name__ == "__main__":
    main()
