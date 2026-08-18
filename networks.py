import torch
import torch.nn as nn
import copy
import math
from torch.nn.functional import log_softmax

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x, start_pos=0):
        seq_len = x.size(1)
        x = x + self.pe[
            :, start_pos:start_pos + seq_len
        ].detach()
        return self.dropout(x)


class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return (
            self.a_2
            * (x - mean)
            / (std + self.eps)
            + self.b_2
        )

def clones(module, N):
    return nn.ModuleList(
        [copy.deepcopy(module) for _ in range(N)]
    )

def subsequent_mask(size):
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(
        torch.ones(attn_shape),
        diagonal=1
    ).type(torch.uint8)
    return subsequent_mask == 0

def attention(
    query,
    key,
    value,
    mask=None,
    dropout=None
):
    d_k = query.size(-1)
    scores = torch.matmul(
        query,
        key.transpose(-2, -1)
    ) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(
            mask == 0,
            -1e9
        )
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return (
        torch.matmul(p_attn, value),
        p_attn
    )

class PositionwiseFeedForward(nn.Module):
    def __init__(
        self,
        d_model,
        d_ff,
        dropout=0.1
    ):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(
            d_model,
            d_ff
        )
        self.w_2 = nn.Linear(
            d_ff,
            d_model
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(
            self.dropout(
                self.w_1(x).relu()
            )
        )

class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(
            sublayer(self.norm(x))
        )

class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(
            d_model,
            vocab
        )

    def forward(self, x):
        return log_softmax(
            self.proj(x),
            dim=-1
        )

class DecoderLayer(nn.Module):
    def __init__(
        self,
        size,
        self_attn,
        feed_forward,
        dropout
    ):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(
            SublayerConnection(
                size,
                dropout
            ),
            2
        )

    def forward(
        self,
        x,
        mask=None,
        cache=None
    ):
        x = self.sublayer[0](
            x,
            lambda x: self.self_attn(
                x,
                x,
                x,
                mask,
                cache
            )
        )
        x = self.sublayer[1](
            x,
            self.feed_forward
        )
        return x

class Decoder(nn.Module):
    def __init__(
        self,
        layer,
        N
    ):
        super(Decoder, self).__init__()
        self.layers = clones(
            layer,
            N
        )
        self.norm = LayerNorm(
            layer.size
        )

    def forward(
        self,
        x,
        mask=None,
        caches=None
    ):
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                mask,
                caches[i] if caches is not None else None
            )
        return self.norm(x)   