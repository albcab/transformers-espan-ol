import logging
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from .tasks.base import Task, collate_encoded_documents
from .dataset import DocumentDataset
from .populations.base import Population
from .sources.base import TokenSource
from .vocabulary import Vocabulary

log = logging.getLogger(__name__)


@dataclass
class Corpus:
    """
    Provides a corpus for the specified population with tokens for the specified
    sources. Splits the data into training, validation and testing partitions
    according to the population splits.
    """

    name: str
    sources: List[TokenSource]
    population: Population
    reference_date: str = "2000-01-01"

    def __post_init__(self) -> None:
        self._reference_date = pd.to_datetime(self.reference_date)

    def combined_sentences(self, split: str) -> pd.DataFrame:
        """
        Combine sentences from all sources, filter to the chosen split,
        and enrich with population info.
        """
        population: pd.DataFrame = self.population.population()
        data_split = getattr(self.population.data_split(), split)

        # collect sentences from each source
        sentences_parts = [self.sentences(s) for s in self.sources]

        # concatenate and sort by RECORD_DATE
        combined_sentences = (
            pd.concat(
                [sp.loc[sp.index.isin(data_split)] for sp in sentences_parts],
                axis=0,
            )
            .sort_values("RECORD_DATE")
            .join(population, how="left")
        )

        # compute AGE
        combined_sentences["BIRTHDAY"] = pd.to_datetime(combined_sentences["BIRTHDAY"])
        combined_sentences["AGE"] = (
            combined_sentences["RECORD_DATE"].dt.year
            - combined_sentences["BIRTHDAY"].dt.year
        )

        # encode RECORD_DATE as days since reference
        combined_sentences["RECORD_DATE"] = (
            combined_sentences["RECORD_DATE"] - self._reference_date
        ).dt.days.astype(int)

        return combined_sentences

    def sentences(self, source: TokenSource) -> pd.DataFrame:
        """
        Returns the sentences from a source, i.e., fields concatenated into tokens.
        """
        tokenized = source.tokenized()
        field_labels = source.field_labels()

        # ensure string dtype
        tokenized = tokenized.astype({x: "string" for x in field_labels})

        # concatenate chosen fields into a sentence
        tokenized["SENTENCE"] = tokenized[field_labels].agg(" ".join, axis=1)

        cols = ["RECORD_DATE", "SENTENCE"]

        return tokenized[cols]#.set_index("USER_ID")

    def prepare(self) -> None:
        """Prepares each dataset split."""
        self.combined_sentences("train")
        self.combined_sentences("val")
        self.combined_sentences("test")


@dataclass
class DataModule(pl.LightningDataModule):
    """
    Main life2vec data processing pipeline. The data is generated based on a corpus
    and a task. The generated data is stored in /processed/<corpus>/<task>, with
    subfolders corresponding to each data split. The remaining parameters are given
    to :class:`torch.utils.data.DataLoader`.

    :param corpus: The corpus to generate data from.
    :param vocabulary: Vocabulary to use.
    :param task: Task to generate data for.

    :param batch_size: Batch size
    :param num_workers: Number of data loading workers
    :param persisten_worksers: Whether to persist workers
    :param pin_memory: Whether to pin memory

    """

    # Data components
    corpus: Corpus
    vocabulary: Vocabulary
    task: Task

    # Data loading params
    batch_size: int = 8
    num_workers: int = 2
    persistent_workers: bool = False
    pin_memory: bool = False
    subset: bool = False
    subset_id: bool = 0  # max 2

    def __post_init__(self) -> None:
        super().__init__()
        assert self.name != ""
        self.task.register(self)
        self.processor = None

    def prepare(self) -> None:
        """Calls :meth:`prepare_data` to prepare the data."""
        self.prepare_data()
        self.setup()

    def prepare_data(self) -> None:
        """Checks whether the data already exists.
        If not, then prepares the corpus and each data split using
        :meth:`prepare_data_split`
        """

        log.info("Preparing corpus...")
        self.corpus.prepare()
        log.info("Prepared corpus.")

        log.info("Preparing vocabulary...")
        self.vocabulary.prepare()
        log.info("Prepared vocabulary.")
        log.info("\tVocabulary size: %s" % self.vocabulary.size())

        log.info("Preparing datasets...")
        self.prepare_data_split("train")
        self.prepare_data_split("val")
        self.prepare_data_split("test")
        log.info("Prepared datasets.")

    def prepare_data_split(self, split: str):
        """Prepare documents for a split (train/val/test).
        In the workshop version this just collects documents
        and wraps them in a PersonDataset.
        """
        # get all sentences for this split
        data = self.corpus.combined_sentences(split)

        # group by user and build PersonDocuments
        documents = []
        for group in data.groupby("USER_ID"):
            doc = self.task.get_document(group)
            documents.append(doc)

        return documents


    def get_dataset(self, split: str, train_preprocessor: bool = True) -> Dataset:
        """Return the dataset for a split, optionally applying a preprocessor."""
        preprocessor = self.task.get_preprocessor(
            is_train=(split == "train") if train_preprocessor else (split == "val")
        )
        dataset = self.prepare_data_split(split)

        return DocumentDataset(dataset, preprocessor)

    def setup(self, stage: Optional[str] = None) -> None:
        """Instantiates the datasets relevant to the given stage"""
        if stage == "fit" or stage is None:
            self.train = self.get_dataset("train")
            self.val = self.get_dataset("val")
        if stage == "test" or stage is None:
            self.test = self.get_dataset("test")

    def get_dataloader(self, dataset: Dataset, shuffle: bool = True) -> DataLoader:
        """Instantiaties and return a dataloader for the given dataset using the
        parameters of the module"""
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            collate_fn=collate_encoded_documents,
            generator=torch.Generator(),
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            multiprocessing_context='fork' if torch.backends.mps.is_available() else None,
        )

    def train_dataloader(self) -> DataLoader:
        """Returns the training dataloader"""
        return self.get_dataloader(self.train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Returns the validation dataloader"""
        return self.get_dataloader(self.val, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        """Returns the test dataloader"""
        return self.get_dataloader(self.test, shuffle=False)
