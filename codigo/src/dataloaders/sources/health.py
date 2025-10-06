from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pandas as pd

from .base import TokenSource


@dataclass
class HealthSource(TokenSource):
    """Generates tokens based on information from the monthly Health dataset.

    :param name: The name of the dataset/source.
    :param fields: The columns to include in the dataset.
    :param input_csv: CSV file from which to load the Synthetic Health Dataset.
    """

    name: str = "health"
    fields: List[str] = field(default_factory=lambda: ["DIAGNOSIS"])
    input_csv: Path = "data/health.csv"
    latest_end_date: str = "01/01/2025"

    def __post_init__(self) -> None:
        self._latest_end_date = pd.to_datetime(self.latest_end_date, dayfirst=True)

    def tokenized(self) -> pd.DataFrame:
        """Loads the indexed data, then tokenizes it."""
        result = (
            self.indexed()
            .assign(DIAGNOSIS=lambda x: "DIAG_" + x.DIAGNOSIS.astype(str))
            # .reset_index()
            # .set_index("USER_ID")
        )
        return result

    def indexed(self) -> pd.DataFrame:
        """
        Loads the parsed data, sets the index, and sorts by RECORD_DATE.
        """
        result = self.parsed().set_index("USER_ID")

        # sort by RECORD_DATE
        result = result.sort_values("RECORD_DATE")

        # convert categorical columns to string
        for col in result.select_dtypes("category").columns:
            result[col] = result[col].astype("string")

        return result

    def parsed(self) -> pd.DataFrame:
        """Parses the CSV file and applies basic filtering."""
        columns = ["USER_ID", "DIAGNOSIS", "RECORD_DATE"]

        df = pd.read_csv(
            self.input_csv,
            usecols=columns,
            na_values="ND",
            dtype={
                "USER_ID": "Int64",   # nullable integer
                "DIAGNOSIS": "string",
            },
        )

        df = (
            df.dropna(subset=["DIAGNOSIS"])
            .assign(
                USER_ID=lambda x: x["USER_ID"].astype(int),
                RECORD_DATE=lambda x: pd.to_datetime(
                    x["RECORD_DATE"], format="%Y-%m-%d", errors="coerce"
                ),
            )
            .loc[lambda x: x["RECORD_DATE"] <= self._latest_end_date]
        )

        return df
