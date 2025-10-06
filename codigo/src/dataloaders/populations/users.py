from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
import numpy as np

from .base import DataSplit, Population


@dataclass
class UserPopulation(Population):
    """
    A cohort of users. Stores static information about each user,
    and creates train/val/test splits.

    :param name: Name of the population
    :param input_csv: Path to the user base
    :param seed: Seed for splitting training, validation, and test datasets
    :param train_val_test: Fractions for (train, val, test). Must sum to 1.
    """

    name: str = "users"
    input_csv: Path = "data/users.csv"

    seed: int = 42
    train_val_test: Tuple[float, float, float] = (0.7, 0.15, 0.15)

    def __post_init__(self) -> None:
        assert abs(sum(self.train_val_test) - 1.0) < 1e-8

    def population(self) -> pd.DataFrame:
        """Load and preprocess the population base."""
        columns = ["USER_ID", "BIRTHDAY", "SEX", "AREA"]

        df = pd.read_csv(
            self.input_csv,
            usecols=columns,
            dtype={
                "USER_ID": "int64",
                "SEX": "string",
                "AREA": "string",
            },
        )

        # simple preprocessing
        df["AREA"] = "A" + df["AREA"].astype(str)
        df["BIRTHDAY"] = pd.to_datetime(
            df["BIRTHDAY"], format="%Y-%m-%d", errors="coerce"
        )

        return df.set_index("USER_ID")

    def data_split(self) -> DataSplit:
        """
        Split data based on :attr:`seed` using :attr:`train_val_test` as ratios
        """

        ids = self.population().index.to_numpy()
        np.random.default_rng(self.seed).shuffle(ids)
        split_idxs = np.round(np.cumsum(self.train_val_test)
                              * len(ids))[:2].astype(int)
        train_ids, val_ids, test_ids = np.split(ids, split_idxs)
        return DataSplit(
            train=train_ids,
            val=val_ids,
            test=test_ids,
        )
