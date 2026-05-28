"""
fusion_model.py — Proposed architecture:
  Teencode Normalisation → XLM-R [CLS] ⊕ FT-Transformer(social features) → Classifier

Compatible with RTX 5070 (sm_120).
"""
import torch
import torch.nn as nn
from transformers import AutoModel

from src.models.ft_transformer import FTTransformer


class FusionEmotionModel(nn.Module):
    """
    Architecture:
      1. XLM-R encodes the normalised text → [CLS] embedding (768-d)
      2. FT-Transformer encodes social features → tabular embedding (ft_embed_dim)
      3. Concatenation: [CLS] ‖ tabular  →  (768 + ft_embed_dim)-d
      4. Dense classifier → num_classes logits

    Args:
        xlmr_name      : HuggingFace model id for XLM-R
        num_features   : number of social / tabular features
        ft_embed_dim   : embedding dim for FT-Transformer
        ft_depth       : number of transformer blocks in FT-T
        ft_heads       : attention heads in FT-T
        ft_dropout     : dropout in FT-T
        fusion_hidden  : size of the fusion dense layer
        fusion_dropout : dropout before classifier
        num_classes    : number of emotion classes
        freeze_xlmr    : if True, freeze XLM-R weights (for fast warm-up)
    """

    def __init__(
        self,
        xlmr_name:     str   = "xlm-roberta-base",
        num_features:  int   = 8,
        ft_embed_dim:  int   = 64,
        ft_depth:      int   = 3,
        ft_heads:      int   = 8,
        ft_dropout:    float = 0.1,
        fusion_hidden: int   = 256,
        fusion_dropout:float = 0.3,
        num_classes:   int   = 7,
        freeze_xlmr:   bool  = False,
    ):
        super().__init__()

        # ── XLM-R backbone ──────────────────────────────────────────────────
        self.xlmr = AutoModel.from_pretrained(xlmr_name)
        xlmr_dim  = self.xlmr.config.hidden_size    # 768

        if freeze_xlmr:
            for p in self.xlmr.parameters():
                p.requires_grad = False

        # ── FT-Transformer for social features ──────────────────────────────
        self.ft_transformer = FTTransformer(
            num_features=num_features,
            embed_dim=ft_embed_dim,
            depth=ft_depth,
            num_heads=ft_heads,
            dropout=ft_dropout,
        )

        # ── Fusion classifier ────────────────────────────────────────────────
        fused_dim = xlmr_dim + ft_embed_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(fused_dim, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    # ── Forward pass ─────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        social_feats:   torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids      : (B, L) tokenised text
            attention_mask : (B, L)
            social_feats   : (B, num_features) normalised social features

        Returns:
            logits : (B, num_classes)
        """
        # Text branch
        xlmr_out = self.xlmr(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb  = xlmr_out.last_hidden_state[:, 0, :]   # (B, 768)

        # Tabular branch
        tab_emb  = self.ft_transformer(social_feats)      # (B, ft_embed_dim)

        # Fusion
        fused    = torch.cat([cls_emb, tab_emb], dim=-1)  # (B, 768+ft_embed_dim)
        logits   = self.fusion_head(fused)
        return logits

    def get_cls_embedding(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return XLM-R [CLS] embedding without gradient (for inference)."""
        with torch.no_grad():
            out = self.xlmr(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]
