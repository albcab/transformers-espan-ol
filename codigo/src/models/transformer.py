import torch
import torch.nn as nn
from src.models.embeddings import Embeddings
from src.models.transformer_utils import ScaleNorm, l2_norm, gelu, gelu_new, swish
import logging

from src.models.modules import EncoderLayer, DecoderLayer


log = logging.getLogger(__name__)

ACT2FN = {
    "gelu": torch.nn.functional.gelu,
    "gelu_custom": gelu,
    "relu": torch.nn.functional.relu,
    "swish": swish,
    "gelu_google": gelu_new,
    "tanh": torch.tanh,
}


class EncoderBERT(nn.Module):
    def __init__(self, hparams):
        """Encoder part of the life2vec model"""
        super(EncoderBERT, self).__init__()
        
        self.hparams = hparams
        # Initialize the Embedding Layer
        self.embedding = Embeddings(hparams=hparams)
        # Initialize the Encoder Blocks
        self.encoders = nn.ModuleList(
            [EncoderLayer(hparams) for _ in range(hparams.n_encoders)]
        )

    def forward(self, x, padding_mask):
        """Forward pass"""
        x = self.embedding(
            tokens=x[:, 0], year=x[:, 1], age=x[:, 2]
        )
        for layer in self.encoders:
            x = torch.einsum("bsh, bs -> bsh", x, padding_mask)
            x = layer(x, mask=padding_mask)
        return x


class Transformer(nn.Module):
    def __init__(self, hparams):
        """Encoder-Decoder version of the life2vec model"""
        super(Transformer, self).__init__()

        self.hparams = hparams
        # Initialize the Embedding Layer
        self.embedding = Embeddings(hparams=hparams)
        # Initialize the Decoder
        self.decoders = nn.ModuleList(
            [DecoderLayer(hparams) for _ in range(hparams.n_decoders)]
        )
        # Initialize the Encoder (change hparams to encoder hparams, bit hacky but dont want to change Perfomer code)
        hparams.hidden_ff = hparams.encoder_hidden_ff
        hparams.hidden_act = hparams.encoder_hidden_act
        hparams.n_heads = hparams.encoder_n_heads
        self.encoders = nn.ModuleList(
            [EncoderLayer(hparams) for _ in range(hparams.n_encoders)]
        )
        # true_tensor = torch.tensor([True])
        # background_padding_mask = true_tensor.repeat(hparams.batch_size, 4)
        # self.register_buffer("background_padding_mask", background_padding_mask, persistent=False)

    def encode(self, z):
        z = self.embedding.forward_indep(z['tokens'].long())
        N, _, _ = z.shape
        true_tensor = torch.tensor([True])
        background_padding_mask = true_tensor.repeat(N, 4)
        for layer in self.encoders:
            z = layer(z, mask=background_padding_mask)
        return z

    def decode(self, x, encoder_hidden_states=None, padding_mask=None):

        # Shape of x_emb: (batch_size, seq_len, d_model)
        x = self.embedding(tokens=x[:, 0], year=x[:, 1], age=x[:, 2])

        for layer in self.decoders:
            x = torch.einsum("bsh, bs -> bsh", x, padding_mask)
            x = layer(x, context=encoder_hidden_states, mask=padding_mask)

        # Shape of logits: (batch_size, seq_len, tuple_size, vocab_size)
        return x


    def forward(self, x, z=None, padding_mask=None):

        encoder_hidden = self.encode(z)

        out = self.decode(x, encoder_hidden_states=encoder_hidden, padding_mask=padding_mask)

        return out


class MaskedLanguageModel(nn.Module):
    """Masked Language Model (MLM) Decoder (for pretraining)"""

    def __init__(self, hparams, act: str = "tanh"):
        super(MaskedLanguageModel, self).__init__()
        self.hparams = hparams
        self.act = ACT2FN[act]
        self.dropout = nn.Dropout(p=self.hparams.emb_dropout)

        self.V = nn.Linear(self.hparams.hidden_size, self.hparams.hidden_size)
        self.g = nn.Parameter(torch.tensor([hparams.hidden_size**0.5]))
        self.out = nn.Linear(
            self.hparams.hidden_size,
            self.hparams.vocab_size,
            bias=False
        )

    def batched_index_select(self, x, dim, indx):
        """Gather the embeddings of tokens that we should make prediction on"""
        indx_ = indx.unsqueeze(2).expand(
            indx.size(0), indx.size(1), x.size(-1))
        return x.gather(dim, indx_)

    def forward(self, logits, batch):
        indx = batch["target_pos"].long()
        logits = self.dropout(self.batched_index_select(logits, 1, indx))
        logits = self.dropout(l2_norm(self.act(self.V(logits))))
        return self.g * self.out(logits)


class SOP_Decoder(nn.Module):
    """Sequence Order Decoder (for pretraining)"""

    def __init__(self, hparams):
        super(SOP_Decoder, self).__init__()
        hidden_size = hparams.hidden_size
        num_targs = hparams.cls_num_targs
        p = hparams.dc_dropout

        self.in_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(p=p)
        self.norm = ScaleNorm(hidden_size=hidden_size, eps=hparams.epsilon)

        self.act = ACT2FN["swish"]
        self.out_layer = nn.Linear(hidden_size, num_targs)

    def forward(self, x, **kwargs):
        """Foraward Pass"""
        x = self.dropout(self.norm(self.act(self.in_layer(x))))
        return self.out_layer(x)


class NextTokenDecoder(nn.Module):
    """Next Token Decoder for last layer of EncDec or decoder only"""

    def __init__(self, hparams):
        super(NextTokenDecoder, self).__init__()
        self.hparams = hparams
        self.out = nn.Linear(
            self.hparams.hidden_size,
            self.hparams.vocab_size,
            bias=False
        )

    def forward(self, logits):
        return self.out(logits)
