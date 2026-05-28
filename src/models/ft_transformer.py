"""
ft_transformer.py — Feature Tokenizer + Transformer (Gorishniy et al., 2021)
adapted for social-media numeric features.

Reference: https://arxiv.org/abs/2106.11959
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    """
    Embeds each numeric feature into a d-dimensional token.
    token_i = W_i * x_i + b_i
    """
    def __init__(self, num_features: int, embed_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, embed_dim))
        self.bias   = nn.Parameter(torch.zeros(num_features, embed_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, F)  →  tokens : (B, F, D)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ff   = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class FTTransformer(nn.Module):
    """
    FT-Transformer for tabular social features.

    Output: (B, embed_dim)  — the mean-pooled token representation.
    """
    def __init__(
        self,
        num_features: int,
        embed_dim:    int  = 64,
        depth:        int  = 3,
        num_heads:    int  = 8,
        dropout:      float = 0.1,
    ):
        super().__init__()
        ffn_dim = embed_dim * 4
        self.tokenizer = FeatureTokenizer(num_features, embed_dim)
        self.blocks     = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ffn_dim, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, F)
        tokens = self.tokenizer(x)        # (B, F, D)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return tokens.mean(dim=1)          # (B, D)
