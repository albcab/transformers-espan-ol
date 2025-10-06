import torch.nn as nn
import time
from src.models.attention import MultiHeadAttention, MultiHeadCrossAttention
from src.models.transformer_utils import ACT2FN, ReZero
import logging

log = logging.getLogger(__name__)


class SublayerConnection(nn.Module):
    """
    A residual connection followed by layer normalisation
    """

    def __init__(
        self, hparams
    ):
        """"""
        super(SublayerConnection, self).__init__()
        hidden_size = hparams.hidden_size

        self.norm = ReZero(hidden_size)

    def forward(self, x, sublayer, **kwargs):
        """
        Apply a residual connection to a sublayer"
        """
        return self.norm(x, sublayer(x, **kwargs))


class PositionWiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    """

    def __init__(self, hparams):
        super(PositionWiseFeedForward, self).__init__()
        self.hidden2ff = nn.Linear(hparams.hidden_size, hparams.hidden_ff)
        self.dropout = nn.Dropout(hparams.fw_dropout)
        self.act = ACT2FN[hparams.hidden_act]
        self.ff2hidden = nn.Linear(hparams.hidden_ff, hparams.hidden_size)

    def forward(self, x):
        """"""
        x = self.act(self.dropout(self.hidden2ff(x)))
        return self.ff2hidden(x)


class EncoderLayer(nn.Module):
    """Encoder/Decoder Block for Encoder/Decoder-only architecture or Encoder block for Encoder-Decoder architecture"""

    def __init__(self, hparams):
        """"""
        super(EncoderLayer, self).__init__()

        start = time.time()

        self.attention = MultiHeadAttention(hparams)
        self.attention_sublayer = SublayerConnection(hparams)

        self.position_wise = PositionWiseFeedForward(hparams)
        self.position_sublayer = SublayerConnection(hparams)

        log.info("EncoderLayer setup is finised:  %.3f s" %
                 (time.time() - start))

    def forward(self, x, mask=None):
        """Forward Pass"""
        x = self.attention_sublayer(x, sublayer=self.attention, mask=mask)
        x = self.position_sublayer(x, sublayer=self.position_wise)

        return x


class DecoderLayer(nn.Module):
    """Decoder Block for an Encoder-Decoder architecture"""

    def __init__(self, hparams):
        """"""
        super(DecoderLayer, self).__init__()

        start = time.time()

        self.attention = MultiHeadAttention(hparams)
        self.attention_sublayer = SublayerConnection(hparams)

        self.position_wise = PositionWiseFeedForward(hparams)
        self.position_sublayer = SublayerConnection(hparams)

        self.cross_attention = MultiHeadCrossAttention(hparams)
        self.cross_attention_sublayer = SublayerConnection(hparams)

        self.cross_position_wise = PositionWiseFeedForward(hparams)
        self.cross_position_sublayer = SublayerConnection(hparams)

        log.info("DecoderLayer setup is finised:  %.3f s" %
                 (time.time() - start))

    def forward(self, x, context, mask=None):
        """Forward Pass"""
        x = self.attention_sublayer(x, sublayer=self.attention, mask=mask)
        x = self.position_sublayer(x, sublayer=self.position_wise)

        x = self.cross_attention_sublayer(x, sublayer=self.cross_attention, context=context)
        x = self.cross_position_sublayer(x, sublayer=self.cross_position_wise)

        return x
