from typing import Tuple

import torch
from torch import nn
from PIL import Image

try:
    from transformers import AutoImageProcessor, AutoModel
except Exception:  # pragma: no cover
    AutoImageProcessor = None
    AutoModel = None


class VisionBackbone(nn.Module):
    """
    Small wrapper around a ViT image encoder.

      - Understand how an image is turned into a sequence of visual tokens.
      - Keep the interface simple: encode_image(image) -> (tokens, mask).
    Later you can swap vit_b_16 for a smaller DeiT-tiny / TinyViT / MobileViT.
    """

    def __init__(self, model_name: str = "facebook/deit-tiny-patch16-224", device: str = "cpu", freeze: bool = True):
        super().__init__()
        self.backbone_name = model_name
        self.device = device
        self.backend = "fallback"
        self.processor = None
        self.model = None
        self.hidden_size = 192

        if AutoImageProcessor is not None and AutoModel is not None:
            try:
                self.processor = AutoImageProcessor.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name)
                self.model.to(device)
                self.hidden_size = int(self.model.config.hidden_size)
                self.backend = "hf"
            except Exception:
                self.processor = None
                self.model = None

        self.fallback_proj = nn.Linear(3, self.hidden_size)
        self.fallback_proj.to(device)

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    def get_model_size(self) -> float:
        """
        Approximate model size in megabytes based on loaded parameters.
        """
        total_bytes = 0
        for param in self.parameters():
            total_bytes += param.numel() * param.element_size()
        return round(total_bytes / (1024 * 1024), 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: tensor of shape [B, 3, H, W]
        returns: visual tokens [B, T, D]
        """
        raise NotImplementedError("Use encode_image() helper instead of calling forward directly.")

    def encode_image(self, image: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert a single PIL image into visual tokens suitable for fusion.

        Returns:
          tokens: [1, T, D] tensor (batch size 1)
          mask:   [1, T] boolean mask (all True for now)
        """
        self.eval()
        with torch.no_grad():
            if self.backend == "hf" and self.processor is not None and self.model is not None:
                processor = self.processor
                model = self.model
                inputs = processor(images=image, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = model(**inputs)
                tokens = outputs.last_hidden_state
            else:
                x = self._pil_to_tensor(image).to(self.device)  # [1, 3, H, W]
                pooled = x.mean(dim=(2, 3))  # [1, 3]
                pooled_hidden = self.fallback_proj(pooled)  # [1, hidden_size]
                tokens = pooled_hidden.unsqueeze(1)  # [1, 1, D]

        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return tokens, mask

    @staticmethod
    def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
        """Resize a PIL image and convert it to a [1, 3, 224, 224] float tensor."""
        resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        data = torch.tensor(list(resized.getdata()), dtype=torch.float32)
        data = data.view(224, 224, 3).permute(2, 0, 1) / 255.0
        return data.unsqueeze(0)
