import os

os.environ["PATH_Tivita_HeiPorSPECTRAL"] = "/home/tay/Documents/datasets/HeiPorSPECTRAL"
from htc import (
    DataPath,
    SpecsGeneration,
    settings,
)
import random
from typing import List, Tuple
from pathlib import Path
import json


# def create_five_fold_splits(subjects: List[str],
#                           test_size: float = 0.2,
#                           random_seed: int = 42) -> List[Tuple[List[str], List[str], List[str]]]:
#     """
#     Create 5-fold train/val/test splits with different test sets for each fold.

#     Args:
#         subjects: List of subject IDs/names
#         test_size: Proportion of data for test set
#         random_seed: Base random seed for reproducibility

#     Returns:
#         List of tuples [(train_subjects, val_subjects, test_subjects)] for each fold
#     """
#     folds = []
#     n_subjects = len(subjects)
#     n_test = int(n_subjects * test_size)

#     for fold in range(5):
#         # Use a different seed for each fold, but derived from the base seed
#         fold_seed = random_seed + fold
#         fold_rng = random.Random(fold_seed)

#         # Make a copy and shuffle for this fold
#         fold_subjects = subjects.copy()
#         fold_rng.shuffle(fold_subjects)

#         # Split off test set for this fold
#         test_subjects = fold_subjects[-n_test:] if n_test > 0 else []
#         remaining_subjects = fold_subjects[:-n_test] if n_test > 0 else fold_subjects[:]

#         # Calculate validation set size
#         n_val = len(remaining_subjects) // 5

#         # Split remaining data into validation and training
#         val_subjects = remaining_subjects[:n_val]
#         train_subjects = remaining_subjects[n_val:]

#         folds.append((train_subjects, val_subjects, test_subjects))

#     return folds


def create_five_fold_splits(subjects, test_size=0.2):
    random.shuffle(subjects)  # Shuffle to ensure randomness in splits
    folds = []
    num_folds = 5
    num_subjects = len(subjects)

    if num_subjects < 4:
        raise ValueError("Not enough subjects to create meaningful splits")

    for _ in range(num_folds):
        fold = random.sample(subjects, 4)  # Pick 4 subjects for this fold
        train = fold[:2]  # First 2 for training
        val = [fold[2]]  # 1 for validation
        test = [fold[3]]  # 1 for testing
        folds.append([train, val, test])

    return folds


class SpecsGenerationThoracic(SpecsGeneration):
    def __init__(self):
        super().__init__(name="pigs_5folds")
        paths = list(DataPath.iterate(settings.data_dirs["HeiPorSPECTRAL"]))
        # self.available_subjects = list(set([path.subject_name for path in paths]))
        self.available_subjects = [
            "P095",
            "P090",
            "P091",
            "P092",
            "P094",
            "P093",
            "P088",
            "P096",
            "P089",
            "P086",
            "P087",
        ]
        self.test_ratio = 0.2
        # [[train, val, test], ...]
        self.folds = create_five_fold_splits(
            self.available_subjects, test_size=self.test_ratio
        )

    def generate_folds(self) -> list[dict]:
        # dataset directory
        data_dir = settings.data_dirs["HeiPorSPECTRAL"]

        # generate spec
        data_specs = []
        for idx, (train, val, test) in enumerate(self.folds):
            # filters
            filter_subjects_train = lambda p: p.subject_name in train
            filter_subjects_val = lambda p: p.subject_name in val
            filter_subjects_test = lambda p: p.subject_name in test
            # get paths
            train_paths = list(
                DataPath.iterate(data_dir, filters=[filter_subjects_train])
            )
            val_paths = list(DataPath.iterate(data_dir, filters=[filter_subjects_val]))
            test_paths = list(
                DataPath.iterate(data_dir, filters=[filter_subjects_test])
            )

            # fold
            fold_name = f"fold_{idx}"
            fold_specs = {
                "fold_name": fold_name,
                "train": {
                    "image_names": [p.image_name() for p in train_paths],
                },
                "val": {"image_names": [p.image_name() for p in val_paths]},
                "test": {
                    "image_names": [p.image_name() for p in test_paths],
                },
            }
            data_specs.append(fold_specs)
        return data_specs


def has_overlap(train_set: set, val_set: set, test_set: set) -> bool:
    """
    Returns True if there is any overlap between the sets, False otherwise.
    """
    return (
        not train_set.isdisjoint(val_set)
        or not train_set.isdisjoint(test_set)
        or not val_set.isdisjoint(test_set)
    )


if __name__ == "__main__":
    """
    # get all available folds
    paths = list(DataPath.iterate(settings.data_dirs["HeiPorSPECTRAL"]))
    # ['P087', 'P089', 'P093', 'P092', 'P095', 'P091', 'P096', 'P086', 'P090', 'P088', 'P094']
    available_subjects = list(set([path.subject_name for path in paths]))
    folds = create_five_fold_splits(available_subjects, test_size=0.1)
    """
    path_name = Path(os.path.dirname(os.path.realpath(__file__)))
    spec_class = SpecsGenerationThoracic()
    spec_class.generate_dataset(target_folder=path_name)

    # run assertions
    with open(path_name / Path(spec_class.name + ".json"), "r") as f:
        data = json.loads(f.read())
    for fold in data:
        print(f"Fold #: {fold['fold_name']}")
        train_subjects = set([x.split("#")[0] for x in fold["train"]["image_names"]])
        val_subjects = set([x.split("#")[0] for x in fold["val"]["image_names"]])
        test_subjects = set([x.split("#")[0] for x in fold["test"]["image_names"]])
        has_any_overlap = has_overlap(train_subjects, val_subjects, test_subjects)
        print(f"Sets have overlap: {has_any_overlap}")
        assert not has_any_overlap
