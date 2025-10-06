import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from random import shuffle

from src.dataloaders.types import Background, PersonDocument, EncodedDocument
from src.dataloaders.tasks.base import Task

log = logging.getLogger(__name__)


@dataclass
class MLM(Task):
    """
    Task for used with Masked language modelling.

    .. todo::
        Describe MLM

    :param mask_ratio: Fraction of tokens to mask.
    :param smart_masking: Whether to apply smart masking (use tokens from the same group when choosing randoms).
    """

    # MLM Specific params
    mask_ratio: float = 0.30

    def encode_document(self, document: PersonDocument) -> "MLMEncodedDocument":

        prefix_sentence = (
            ["[CLS]"] +
            Background.get_sentence(document.background)
        )

        ############################################
        # SOP TASK
        document, targ_sop = self.sop_task(document)
        ############################################

        sentences = prefix_sentence + document.lifeseq
        yearseq = [0] * len(prefix_sentence) + document.yearseq
        ageseq = [0.0] * len(prefix_sentence) + document.ageseq

        token2index = self.datamodule.vocabulary.token2index
        unk_id = token2index["[UNK]"]

        token_ids = np.array([token2index.get(x, unk_id) for x in sentences])
        masked_sentences, masked_indx, masked_tokens = self.mlm_mask(token_ids.copy())

        length = len(token_ids)

        input_ids = np.zeros((3, self.max_length))
        input_ids[0, :length] = masked_sentences
        input_ids[1, :length] = yearseq
        input_ids[2, :length] = ageseq

        padding_mask = np.repeat(False, self.max_length)
        padding_mask[:length] = True

        original_sequence = np.zeros(self.max_length)
        original_sequence[:length] = token_ids

        sequence_id = np.array(document.person_id)

        return MLMEncodedDocument(
            sequence_id=sequence_id,
            input_ids=input_ids,
            padding_mask=padding_mask,
            target_tokens=masked_tokens,
            target_pos=masked_indx,
            target_sop=targ_sop,
            original_sequence=original_sequence,
        )

    def sop_task(self, document: PersonDocument):
        p = np.random.rand(1)
        if p < 0.05:
            document.lifeseq.reverse()
            targ_sop = 1
        elif p > 0.95:
            shuffle(document.lifeseq)
            targ_sop = 2
        else:
            targ_sop = 0

        return document, targ_sop

    def mlm_mask(
        self, token_ids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mask out the tokens for mlm training"""

        vocabulary = self.datamodule.vocabulary
        token2index = vocabulary.token2index

        unk_id = token2index["[UNK]"]
        mask_id = token2index["[MASK]"]

        # limit is length of an actual sequence
        n_tokens = len(token_ids)

        num_tokens_to_mask = np.floor(
            n_tokens * self.mask_ratio).astype(np.int32)
        # firt 10% of tokens won't be changed
        pos_unchange = np.floor(num_tokens_to_mask * 0.1).astype(np.int32)
        # last 10% of tokens would be random ; the rest will be changed
        pos_random = num_tokens_to_mask - pos_unchange

        # we do not mask SEP and UNK
        legal_mask = token_ids[1:] != unk_id
        legal_indx = np.arange(start=1, stop=n_tokens)[legal_mask]

        indx_to_mask = np.random.choice(
            a=legal_indx, size=num_tokens_to_mask, replace=False
        )

        max_masked_num = np.floor(
            self.mask_ratio * self.max_length).astype(np.int32)

        # positions of the masked tokens
        y_indx = np.full(shape=max_masked_num,
                         fill_value=int(self.max_length - 1))
        y_indx[: len(indx_to_mask)] = indx_to_mask.copy()

        # remember the actual tokens on positions
        y_token = np.zeros(shape=max_masked_num)
        y_token[: len(indx_to_mask)] = token_ids[indx_to_mask].copy()

        # masked token_ids #rather change the sampling domain for accurate masking
        # ratio?
        token_ids[indx_to_mask[pos_unchange:pos_random]] = mask_id

        vocab_size = len(token2index)
        n_general_tokens = len(vocabulary.general_tokens)

        token_ids[indx_to_mask[pos_random:]] = torch.randint(
            # low we do not mask any special tokens
            low=n_general_tokens,
            high=vocab_size,
            size=(1, len(indx_to_mask[pos_random:])),
        )
        return token_ids, y_indx, y_token


@dataclass
class MLMEncodedDocument(EncodedDocument[MLM]):
    sequence_id: np.ndarray
    input_ids: np.ndarray
    padding_mask: np.ndarray
    target_tokens: np.ndarray
    target_pos: np.ndarray
    target_sop: np.ndarray
    original_sequence: np.ndarray
