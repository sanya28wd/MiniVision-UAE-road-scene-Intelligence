from typing import Tuple

import torch
from torch import nn


class SimpleFusion(nn.Module):
    """
    Simple fusion module for Week 2.

    Idea:
      - Take a global visual token [1, D_v] and a CLS-like text token [1, D_t].
      - Project both into a shared hidden size and combine them.
    This is a very lightweight alternative to full cross-attention, good for learning.
    """

    def __init__(self, dim_visual: int, dim_text: int, dim_hidden: int = 512):
        super().__init__()
        self.visual_proj = nn.Linear(dim_visual, dim_hidden)
        self.text_proj = nn.Linear(dim_text, dim_hidden)
        self.activation = nn.Tanh()

    def forward(self, visual_tokens: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        visual_tokens: [1, T_v, D_v] (we expect T_v=1 for now)
        text_tokens:   [1, T_t, D_t] (we use the first token as a summary)

        Returns:
          fused: [1, dim_hidden]
        """
        # Take the first token from each sequence as a global summary.
        v = visual_tokens[:, 0, :]  # [1, D_v]
        t = text_tokens[:, 0, :]    # [1, D_t]
        if v.shape[-1] != self.visual_proj.in_features:
            raise RuntimeError(
                f"Fusion visual dim mismatch: got D_v={v.shape[-1]}, "
                f"expected {self.visual_proj.in_features}."
            )
        if t.shape[-1] != self.text_proj.in_features:
            raise RuntimeError(
                f"Fusion text dim mismatch: got D_t={t.shape[-1]}, "
                f"expected {self.text_proj.in_features}."
            )

        v_h = self.visual_proj(v)
        t_h = self.text_proj(t)
        fused = self.activation(v_h + t_h)
        return fused  # [1, dim_hidden]
