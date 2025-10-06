import torch
import torch.nn as nn
from src.models.transformer_utils import ReZero

import logging
log = logging.getLogger(__name__)


class Embeddings(nn.Module):
    """Class for token, position, segment and backgound embedding."""

    def __init__(self, hparams):
        super(Embeddings, self).__init__()
        embedding_size = hparams.hidden_size

        # Initialize Token/Concept embedding matrix
        self.token = nn.Embedding(
            hparams.vocab_size,
            embedding_size,
            padding_idx=0
        )
        # Uniformly initialise the weights of the embedding matrix
        d = 0.01
        nn.init.uniform_(self.token.weight, a=-d, b=d)

        # Initialize Time2Vec embeddings
        self.age = PositionalEmbedding(1, hparams.hidden_size, torch.cos)
        self.year = PositionalEmbedding(1, hparams.hidden_size, torch.sin)

        # Initialize Sinusoidal positional embeddings
        self.pos_emb = FixedPositionalEmbedding(hparams.hidden_size, hparams.max_length)

        # Initialize ReZero connections
        self.res_age = ReZero(hparams.hidden_size, simple=True, fill=0)
        self.res_year = ReZero(hparams.hidden_size, simple=True, fill=0)
        self.res_pos = ReZero(hparams.hidden_size, simple=True, fill=0)
        self.dropout = nn.Dropout(hparams.emb_dropout)

    def forward(self, tokens, year, age):
        """"""
        tokens = self.token(tokens)

        pos = self.year(year.float().unsqueeze(-1))
        pos[:, :1] *= 0
        tokens = self.res_year(tokens, pos)

        pos = self.age(age.float().unsqueeze(-1))
        pos[:, :1] *= 0
        tokens = self.res_age(tokens, pos)

        pos = self.pos_emb(tokens)
        tokens = self.res_pos(tokens, pos)

        return self.dropout(tokens)
    
    def forward_indep(self, tokens):
        """"""
        return self.dropout(self.token(tokens))


# TIME2VEC IMPLEMENTATION

def t2v(tau, f, w, b, w0, b0, arg=None):
    """Time2Vec function"""
    if arg:
        v1 = f(torch.matmul(tau, w) + b, arg)
    else:
        v1 = f(torch.matmul(tau, w) + b)
    v2 = torch.matmul(tau, w0) + b0
    return torch.cat([v1, v2], -1)


class PositionalEmbedding(nn.Module):
    """Implementation of Time2Vec"""

    def __init__(self, in_features, out_features, f):
        super(PositionalEmbedding, self).__init__()

        self.w0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.w = nn.parameter.Parameter(
            torch.randn(in_features, out_features - 1))
        self.b = nn.parameter.Parameter(
            torch.randn(in_features, out_features - 1))
        self.f = f

        d = 0.01
        nn.init.uniform_(self.w0, a=-d, b=d)
        nn.init.uniform_(self.b0, a=-d, b=d)
        nn.init.uniform_(self.w, a=-d, b=d)
        nn.init.uniform_(self.b, a=-d, b=d)

    def forward(self, tau):
        return t2v(tau, self.f, self.w, self.b, self.w0, self.b0)


# sinusoidal positional embeddings

class FixedPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len, base=10000):
        super().__init__()
        inv_freq = 1. / (base ** (torch.arange(0, dim, 2).float() / dim))
        position = torch.arange(0, max_seq_len, dtype=torch.float)
        sinusoid_inp = torch.einsum("i,j->ij", position, inv_freq)
        emb = torch.cat((sinusoid_inp.sin(), sinusoid_inp.cos()), dim=-1)
        self.register_buffer('emb', emb)

    def forward(self, x):
        return self.emb[None, :x.shape[1], :].to(x)
