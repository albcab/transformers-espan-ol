from dataclasses import asdict, dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Callable, Dict, List, TypeVar

import pandas as pd
import torch
from functools import partial


from src.dataloaders.types import Background, PersonDocument

if TYPE_CHECKING:
    from src.dataloaders.datamodule import DataModule
    from src.dataloaders.types import EncodedDocument


def collate_encoded_documents(
    batch: List["EncodedDocument"],
) -> Dict[str, torch.Tensor]:
    dicts = [asdict(x) for x in batch]
    return torch.utils.data.default_collate(dicts)  # type: ignore


_TaskT = TypeVar("_TaskT", bound="Task")


def preprocessor(task: _TaskT, x: PersonDocument, is_train: bool) -> "EncodedDocument[_TaskT]":
    x = task.clip_document(x)
    return task.encode_document(x)


@dataclass
class Task:
    """
    Base class for processing :class:`src.data.types.PersonDocument` objects
    for various ML tasks. Includes default implementations for clipping and augmenting
    documents.
    In order to implement a new task, we have to implement the :meth:`encode_sequence`,
    which defines how the documents should be encoded for a specific task, ie. what
    input the forward method of the model expects for the task in question.

    Also defines a default implementation for pulling :class:`PersonDocument` objects
    out of the sentence data provided by the :class:`src.data.Corpus`. Task
    implementations can extend this method and save task-specific information in the
    :attr:`task_info` field

    :param name: The name of the task.
    :param max_length: The maximum length of the encoded documents
    :param no_sep: If True, don't include the [SEP] token between sentences.

    :param p_timecut:
    :param p_resample:
    :param p_abspos_noise:
    :param p_hide_background:
    :param p_shuffle_sentences:

    :param shuffle_within_sentences:


    .. todo::
        Confirm this is what no_sep is actually for since this has always been False as
        far as I (Søren) know

    """

    # General
    name: str
    max_length: int

    # Task specific
    ...

    def register(self, datamodule: "DataModule") -> None:
        self.datamodule = datamodule

    def get_preprocessor(
        self: _TaskT, is_train: bool
    ) -> Callable[[PersonDocument], "EncodedDocument[_TaskT]"]:

        return partial(preprocessor, self, is_train=is_train)

    def clip_document(self, document: PersonDocument) -> PersonDocument:

        max_sequence_length = self.max_length

        #ASSUMING ONLY ONE TOKEN PER SENTENCE!!!
        lengths = [1 for s in document.lifeseq]
        clip_idx = None
        for i, x in enumerate(accumulate(reversed(lengths))):
            if x > max_sequence_length:
                clip_idx = i
                break

        if clip_idx is not None:
            document.lifeseq = document.lifeseq[-clip_idx:]
            document.yearseq = document.yearseq[-clip_idx:]
            document.ageseq = document.ageseq[-clip_idx:]

        return document

    def encode_document(
        self: _TaskT, document: PersonDocument
    ) -> "EncodedDocument[_TaskT]":
        raise NotImplementedError

    def get_document(self, person_sentences: pd.DataFrame) -> PersonDocument:

        person_id, person_sentences = person_sentences
        #ASSUMING ONLY ONE TOKEN PER SENTENCE!!!
        lifeseq = person_sentences.SENTENCE.tolist()
        yearseq = (person_sentences.RECORD_DATE + 1).tolist()
        ageseq = person_sentences.AGE.tolist()

        birthday = person_sentences.BIRTHDAY.iloc[0]
        sex = person_sentences.SEX.iloc[0]
        area = person_sentences.AREA.iloc[0]

        background = Background(
            gender=sex,
            birth_month=birthday.month,
            birth_year=birthday.year,
            area=area,
        )

        return PersonDocument(
            person_id=person_id,
            lifeseq=lifeseq,
            yearseq=yearseq,
            ageseq=ageseq,
            background=background,
        )
