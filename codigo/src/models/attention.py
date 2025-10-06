import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

log = logging.getLogger(__name__)


def scaled_dot_product_attention(Q, K, V, mask=None):
    # Compute the dot products between Q and K, then scale by the square root of the key dimension
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

    # Apply mask if provided (useful for masked self-attention in transformers)
    if mask is not None:
        mask = mask[:, None, :, None]
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Softmax to normalize scores, producing attention weights
    attention_weights = F.softmax(scores, dim=-1)
    
    # Compute the final output as weighted values
    output = torch.matmul(attention_weights, V)
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """Multi Head Attention Module"""

    def __init__(self, hparams):
        super(MultiHeadAttention, self).__init__()
        assert hparams.hidden_size % hparams.n_heads == 0, "Embedding size must be divisible by number of heads"
        
        self.num_heads = hparams.n_heads
        self.head_dim = hparams.hidden_size // hparams.n_heads

        # Linear layers for Q, K, V for all heads
        self.query = nn.Linear(hparams.hidden_size, hparams.hidden_size)
        self.key = nn.Linear(hparams.hidden_size, hparams.hidden_size)
        self.value = nn.Linear(hparams.hidden_size, hparams.hidden_size)
        
        # Output linear layer
        self.fc_out = nn.Linear(hparams.hidden_size, hparams.hidden_size)

    def forward(self, x, mask=None):
        N, seq_len, hidden_size = x.shape
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Reshape Q, K, V to (N, num_heads, seq_len, head_dim)
        Q = Q.view(N, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(N, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(N, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Perform scaled dot-product attention and concatenate heads
        out, _ = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(N, seq_len, hidden_size)

        # Final linear transformation
        return self.fc_out(out)


class MultiHeadCrossAttention(nn.Module):
    """Multi Head Cross Attention Module"""

    def __init__(self, hparams):
        super(MultiHeadCrossAttention, self).__init__()
        assert hparams.hidden_size % hparams.n_heads == 0, "Embedding size must be divisible by number of heads"

        self.num_heads = hparams.n_heads
        self.head_dim = hparams.hidden_size // hparams.n_heads

        # Linear layers for Q, K, V
        self.query = nn.Linear(hparams.hidden_size, hparams.hidden_size)
        self.key = nn.Linear(hparams.hidden_size, hparams.hidden_size)
        self.value = nn.Linear(hparams.hidden_size, hparams.hidden_size)
        
        # Final linear layer after concatenating heads
        self.fc_out = nn.Linear(hparams.hidden_size, hparams.hidden_size)

    def forward(self, target, context):
        N, seq_len, hidden_size = target.shape
        N, context_len, _ = context.shape
        Q = self.query(target)
        K = self.key(context)
        V = self.value(context)

        # Reshape Q, K, V to (N, num_heads, seq_len, head_dim)
        Q = Q.view(N, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(N, context_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(N, context_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Perform attention calculation (self or cross)
        out, _ = scaled_dot_product_attention(Q, K, V, mask=None)
        out = out.transpose(1, 2).contiguous().view(N, seq_len, hidden_size)

        return self.fc_out(out)
