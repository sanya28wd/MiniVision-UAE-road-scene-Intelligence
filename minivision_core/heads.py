from typing import Dict

import torch
from torch import nn


class CaptionHead(nn.Module):
    """
    Very simple captioning head for Week 2.

    For now:
      - Takes a fused representation [1, H].
      - Projects to a small vocabulary of placeholder words.
    Later you will replace this with a real text decoder (e.g., Flan-T5).
    """

    def __init__(self, hidden_dim: int, vocab_size: int = 10):
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, vocab_size)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        """
        fused: [1, H]
        returns: logits [1, vocab_size]
        """
        return self.classifier(fused)


class EmotionHead(nn.Module):
    """
    Simple emotion classifier head.
    """

    def __init__(self, hidden_dim: int, num_classes: int = 4):
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        """
        fused: [1, H]
        returns: logits [1, num_classes]
        """
        return self.classifier(fused)


EMOTION_LABELS = ["calm", "happy", "sad", "other"]

def logits_to_emotion_probs(logits: torch.Tensor) -> Dict[str, float]:
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    return {label: float(p) for label, p in zip(EMOTION_LABELS, probs)}

