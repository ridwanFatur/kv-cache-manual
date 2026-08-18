import torch.nn as nn
import copy

from networks import PositionalEncoding, Embeddings, PositionwiseFeedForward, subsequent_mask, \
    Generator, Decoder, DecoderLayer
    
from multihead_attention import MultiHeadedAttention

class MainDecoder(nn.Module):
    def __init__(
        self,
        N=6,
        d_model=512,
        d_ff=2048,
        h=8,
        dropout=0.1,
        vocab=11
    ):
        super(MainDecoder, self).__init__()
        c = copy.deepcopy
        attn = MultiHeadedAttention(
            h,
            d_model
        )
        ff = PositionwiseFeedForward(
            d_model,
            d_ff,
            dropout
        )
        position = PositionalEncoding(
            d_model,
            dropout
        )
        self.embed = nn.Sequential(
            Embeddings(
                d_model,
                vocab
            ),
            c(position)
        )
        self.decoder = Decoder(
            DecoderLayer(
                d_model,
                c(attn),
                c(ff),
                dropout
            ),
            N
        )
        self.generator = Generator(
            d_model,
            vocab
        )
        for p in self.parameters():

            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, ys):
        mask = subsequent_mask(
            ys.size(1)
        ).to(ys.device)
        x = self.embed(ys)
        x = self.decoder(
            x,
            mask
        )
        return self.generator(x)

    def init_cache(self):
        caches = []
        for _ in self.decoder.layers:
            caches.append(
                {
                    "key": None,
                    "value": None
                }
            )
        return caches

    def forward_cache(
        self,
        ys,
        caches,
        position
    ):
        x = self.embed[0](ys)
        x = self.embed[1](
            x,
            start_pos=position
        )
    
        if caches[0]["key"] is None:
            mask = subsequent_mask(
                ys.size(1)
            ).to(ys.device)
        else:
            mask = None
    
        x = self.decoder(
            x,
            mask=mask,
            caches=caches
        )
    
        logits = self.generator(x)
    
        return logits