"""frozen CLIP ViT-B/32（vision + text）：用于评估的 CLIPScore。"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class ClipImageEncoder:
    """frozen CLIP 模型，输出归一化 embedding（用于 CLIPScore）。

    frames: Sequence[uint8 [H, W, 3]]（RGB）-> [N, 512] L2 归一化 image embedding
    prompts: Sequence[str] -> [N, 512] L2 归一化 text embedding
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self._processor: CLIPProcessor = CLIPProcessor.from_pretrained(
            str(model_dir)
        )
        self._model: CLIPModel = CLIPModel.from_pretrained(str(model_dir)).eval()
        self._model.requires_grad_(False)
        self._device: torch.device = torch.device(device)
        self._dtype: torch.dtype = dtype
        self._model.to(self._device)
        self._dim: int = int(self._model.config.projection_dim)

    @property
    def hidden_dim(self) -> int:
        return self._dim

    def _pool(self, output: object) -> torch.Tensor:
        """兼容 transformers 4.x（直接返回 tensor）与 5.x（pooler_output 字段）。"""
        features = getattr(output, "pooler_output", output)
        if not isinstance(features, torch.Tensor):
            raise TypeError(f"unexpected CLIP feature output: {type(output)}")
        return features.float()

    @torch.no_grad()
    def encode_images(self, frames: Sequence[np.ndarray]) -> torch.Tensor:
        """frames: Sequence[uint8 [H, W, 3]] -> [N, hidden_dim]（L2 归一化）。"""
        if len(frames) == 0:
            raise ValueError("frames must be non-empty")
        inputs = self._processor(images=list(frames), return_tensors="pt")
        pixel_values: torch.Tensor = inputs["pixel_values"].to(self._device)
        with self._autocast():
            output = self._model.get_image_features(pixel_values=pixel_values)
        return F.normalize(self._pool(output), dim=-1)

    @torch.no_grad()
    def encode_texts(self, prompts: Sequence[str]) -> torch.Tensor:
        """prompts: Sequence[str] -> [N, hidden_dim]（L2 归一化）。"""
        if len(prompts) == 0:
            raise ValueError("prompts must be non-empty")
        inputs = self._processor(
            text=list(prompts), return_tensors="pt", padding=True
        )
        input_ids: torch.Tensor = inputs["input_ids"].to(self._device)
        attention_mask: torch.Tensor = inputs["attention_mask"].to(self._device)
        with self._autocast():
            output = self._model.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            )
        return F.normalize(self._pool(output), dim=-1)

    def _autocast(self) -> AbstractContextManager[None]:
        """bf16/fp16 时返回 CUDA autocast 上下文；fp32 或 CPU 时为空上下文。"""
        if self._device.type == "cuda" and self._dtype is not torch.float32:
            return torch.amp.autocast("cuda", dtype=self._dtype)
        return contextlib.nullcontext()
