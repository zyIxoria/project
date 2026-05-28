"""
xlmr_model.py — XLM-RoBERTa fine-tuned for Vietnamese emotion classification.
Compatible with RTX 5070 (sm_120 / CUDA 12.x).
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class XLMRClassifier(nn.Module):
    """
    XLM-RoBERTa backbone + classification head.

    The [CLS] token representation is fed through a dropout → linear layer.
    """
    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        num_classes: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size   # 768 for xlm-roberta-base
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # [CLS] representation
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        logits = self.classifier(cls)
        return logits

    def get_cls_embedding(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the [CLS] embedding (used in Fusion model)."""
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]
