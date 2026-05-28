"""
dnn_tfidf.py — Baseline: TF-IDF features → PyTorch DNN → Softmax.
"""
import torch
import torch.nn as nn


class DNNClassifier(nn.Module):
    """
    Fully-connected DNN for TF-IDF input.

    Args:
        input_dim   : TF-IDF feature dimension
        hidden_dims : list of hidden layer sizes
        num_classes : number of output classes
        dropout     : dropout probability
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        num_classes: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # raw logits — use CrossEntropyLoss
