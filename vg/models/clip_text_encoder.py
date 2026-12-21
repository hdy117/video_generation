"""frozen CLIP ViT-B/32 文本塔：把 prompt 编码成 token 级 embedding（供 cross-attention）。"""

from __future__ import annotations

import contextlib
from contextlib import AbstractContextManager
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class EncodedText:
    """token 级文本 embedding。

    embeddings: float [N, max_length, 512]
    attention_mask: bool [N, max_length]，True 表示真实 token（非 padding）
    """

    embeddings: torch.Tensor
    attention_mask: torch.Tensor


class ClipTextEncoder:
    """frozen CLIP 文本编码器（只加载 text tower，63M 参数，冻结）。

    prompts: Sequence[str] 长度 N
        -> embeddings: float [N, max_length, 512]
        -> attention_mask: bool [N, max_length]
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 77,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        # 延迟 import transformers：text tower 单独 63M 参数，CLIPModel 还会加载
        # 用不到的 vision tower，所以这里只加载 CLIPTextModel。
        from transformers import CLIPTextModel, CLIPTokenizer

        self._tokenizer: CLIPTokenizer = CLIPTokenizer.from_pretrained(
            str(model_dir)
        )
        self._model: CLIPTextModel = CLIPTextModel.from_pretrained(
            str(model_dir)
        ).eval()
        # 冻结参数：CLIP 只做条件，不参与训练
        self._model.requires_grad_(False)
        self._device: torch.device = torch.device(device)
        self._dtype: torch.dtype = dtype
        self._max_length: int = int(max_length)
        # 权重保持 fp32（与 WanVAE 一致），bf16 由 autocast 处理
        self._model.to(self._device)
        self._hidden_dim: int = int(self._model.config.hidden_size)

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    @torch.no_grad()
    def encode(self, prompts: Sequence[str]) -> EncodedText:
        """把 prompts 编码成 token embedding [N, max_length, hidden_dim] + mask。"""
        if not isinstance(prompts, Sequence) or len(prompts) == 0:
            raise ValueError("prompts must be a non-empty sequence of str")
        if any(not isinstance(prompt, str) for prompt in prompts):
            raise ValueError("every prompt must be a str")

        batch = self._tokenizer(
            list(prompts),
            padding="max_length",
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        input_ids: torch.Tensor = batch["input_ids"].to(self._device)
        attention_mask: torch.Tensor = batch["attention_mask"].to(self._device)
        with self._autocast():
            hidden: torch.Tensor = self._model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
        return EncodedText(
            embeddings=hidden.float(),
            attention_mask=attention_mask.bool(),
        )

    def _autocast(self) -> AbstractContextManager[None]:
        """bf16/fp16 时返回 CUDA autocast 上下文；fp32 或 CPU 时为空上下文。"""
        if self._device.type == "cuda" and self._dtype is not torch.float32:
            return torch.amp.autocast("cuda", dtype=self._dtype)
        return contextlib.nullcontext()
