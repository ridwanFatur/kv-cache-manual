import torch.nn as nn
import torch
from networks import attention, clones

class MultiHeadedAttention(nn.Module):
    def __init__(
        self,
        h,
        d_model,
        dropout=0.1
    ):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(
            nn.Linear(d_model, d_model),
            4
        )
        self.attn = None
        self.dropout = nn.Dropout(
            p=dropout
        )

    def forward(
        self,
        query,
        key,
        value,
        mask=None,
        cache=None
    ):
        if mask is not None:
            mask = mask.unsqueeze(1)

        nbatches = query.size(0)
        query = self.linears[0](query)
        key = self.linears[1](key)
        value = self.linears[2](value)
        query = query.view(
            nbatches,
            -1,
            self.h,
            self.d_k
        ).transpose(1, 2)
        key = key.view(
            nbatches,
            -1,
            self.h,
            self.d_k
        ).transpose(1, 2)
        value = value.view(
            nbatches,
            -1,
            self.h,
            self.d_k
        ).transpose(1, 2)


        if cache is not None:
            if cache["key"] is not None:
                key = torch.cat(
                    [
                        cache["key"],
                        key
                    ],
                    dim=2
                )
            if cache["value"] is not None:
                value = torch.cat(
                    [
                        cache["value"],
                        value
                    ],
                    dim=2
                )
            cache["key"] = key
            cache["value"] = value

        x, self.attn = attention(
            query,
            key,
            value,
            mask=mask,
            dropout=self.dropout
        )

        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(
                nbatches,
                -1,
                self.h * self.d_k
            )
        )
        return self.linears[-1](x)
