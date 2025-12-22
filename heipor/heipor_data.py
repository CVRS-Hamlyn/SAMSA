"""
Dataset download:
https://heiporspectral.org


Geneal info:
https://github.com/IMSY-DKFZ/htc/blob/main/tutorials/General.ipynb


Trainning a network:
https://github.com/IMSY-DKFZ/htc/blob/main/tutorials/network_training/NetworkTraining.ipynb


Example KFold:
https://github.com/IMSY-DKFZ/htc/blob/bd252fcf2a2065e3c28567eaa2f892f2908eb0b8/htc/models/data/run_pig_dataset.py#L147
"""

import os

os.environ["PATH_Tivita_HeiPorSPECTRAL"] = "/home/tay/Documents/datasets/HeiPorSPECTRAL"
from htc import (
    Config,
    DataPath,
    DatasetImage,
    LabelMapping,
    settings,
    settings_atlas,
    tivita_wavelengths,
)
import torch
