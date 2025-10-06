import logging
from dataclasses import dataclass
from typing import TypeVar, Dict

import numpy as np

from src.dataloaders.types import Background, PersonDocument, EncodedDocument
from src.dataloaders.tasks.base import Task

log = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class Decode(Task):

    def encode_document(self, document: PersonDocument) -> "DecoderEncodedDocument":

        lifeseq = (
            ["[BOL]"] + 
            document.lifeseq
        )
        yearseq = [0] + document.yearseq
        ageseq = [0.0] + document.ageseq

        token2index = self.datamodule.vocabulary.token2index
        unk_id = token2index["[UNK]"]

        # print(flat_lifeseq[500:550])
        token_ids = np.array([token2index.get(x, unk_id) for x in lifeseq])
        background_ids = Background.get_background(document.background, token2index)
        input_sentences = token_ids[:-1]
        yearseq = yearseq[:-1]
        ageseq = ageseq[:-1]

        length = len(input_sentences)

        target_tokens = np.zeros(self.max_length)
        target_tokens[:length] = token_ids[1:].copy()

        input_ids = np.zeros((3, self.max_length))
        input_ids[0, :length] = input_sentences
        input_ids[1, :length] = yearseq
        input_ids[2, :length] = ageseq

        padding_mask = np.repeat(False, self.max_length)
        padding_mask[:length] = True

        original_sequence = np.zeros(self.max_length)
        original_sequence[:(length + 1)] = token_ids

        sequence_id = np.array(document.person_id)

        return DecoderEncodedDocument(
            sequence_id=sequence_id,
            background_ids=background_ids,
            input_ids=input_ids,
            padding_mask=padding_mask,
            target_tokens=target_tokens,
            original_sequence=original_sequence,
        )


@dataclass
class DecoderEncodedDocument(EncodedDocument[Decode]):
    sequence_id: np.ndarray
    background_ids: Dict[str, np.ndarray]
    input_ids: np.ndarray
    padding_mask: np.ndarray
    target_tokens: np.ndarray
    original_sequence: np.ndarray
