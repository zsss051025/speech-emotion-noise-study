"""Small pooling heads for learning; not the Leygue et al. full architecture."""
import torch
from torch import nn


class PoolingClassifier(nn.Module):
    def __init__(self, pooling="mean", input_dim=768, hidden_dim=256, classes=4,
                 score_hidden=64):
        super().__init__()
        if pooling not in ("mean", "attention"):
            raise ValueError("pooling must be mean or attention")
        self.pooling = pooling
        self.pre_net = nn.Linear(input_dim, hidden_dim)
        self.activate = nn.ReLU()
        self.post_net = nn.Linear(hidden_dim, classes)
        if pooling == "attention":
            self.scorer = nn.Sequential(nn.Linear(hidden_dim, score_hidden),
                                        nn.ReLU(), nn.Linear(score_hidden, 1, bias=False))
            # Start with uniform valid-frame weights, matching mean pooling.
            # The final scorer layer learns first; the earlier layer can then learn.
            nn.init.zeros_(self.scorer[-1].weight)

    def forward(self, x, padding_mask=None, return_attention=False):
        # This follows the existing collate convention: True means padding.
        if x.ndim != 3 or x.shape[-1] != self.pre_net.in_features:
            raise ValueError("Expected [batch, time, input_dim] features")
        if padding_mask is None:
            padding_mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        if padding_mask.shape != x.shape[:2] or padding_mask.dtype != torch.bool:
            raise ValueError("padding_mask must be a boolean [batch, time] tensor")
        if padding_mask.device != x.device:
            raise ValueError("Features and padding_mask must use the same device")
        if padding_mask.all(dim=1).any().item():
            raise ValueError("Each utterance must contain at least one valid frame")

        h = self.activate(self.pre_net(x))                         # [B,T,256]
        valid = ~padding_mask
        if self.pooling == "mean":
            weights = valid.to(h.dtype) / valid.sum(1, keepdim=True)
            pooled = h.masked_fill(padding_mask.unsqueeze(-1), 0).sum(1)
            pooled = pooled / valid.sum(1, keepdim=True)           # [B,256]
        else:
            scores = self.scorer(h).squeeze(-1)                    # [B,T]
            scores = scores.masked_fill(padding_mask, -torch.inf)
            weights = torch.softmax(scores, dim=1)                 # [B,T]
            pooled = (h * weights.unsqueeze(-1)).sum(dim=1)        # [B,256]
        logits = self.post_net(pooled)                            # [B,4]
        return (logits, weights) if return_attention else logits
