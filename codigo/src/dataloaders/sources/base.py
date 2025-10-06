from dataclasses import dataclass
from typing import List
import pandas as pd


@dataclass
class TokenSource:
    """
    Base class for token sources.

    Subclass this and implement :meth:`tokenized` to define a new source of tokens.

    :param name: Name of the source (useful when combining multiple sources).
    :param fields: Columns to concatenate into tokenized sentences.
    """

    name: str
    fields: List[str]

    def tokenized(self) -> pd.DataFrame:
        """
        Return the tokenized data as a pandas DataFrame.

        Expected columns:
        - USER_ID (index)
        - RECORD_DATE (datetime)
        - One column per field in :attr:`fields`

        Optional:
        - AGE (if already provided, otherwise will be computed later)

        The DataFrame should be sorted by RECORD_DATE within each USER_ID.
        """
        raise NotImplementedError

    def prepare(self) -> None:
        """Convenience method that just calls :meth:`tokenized`."""
        self.tokenized()

    def field_labels(self) -> List[str]:
        """Return the field names used for tokenization."""
        return self.fields
