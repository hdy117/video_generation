"""Frozen CLIP ViT-B/32 text tower producing token embeddings for cross-attention."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class EncodedText:
    """Token-level text embeddings.

    embeddings: float [N, max_length, 512]
    attention_mask: bool [N, max_length], True marks real tokens (not padding)
    """

    embeddings: torch.Tensor
    attention_mask: torch.Tensor


class ClipTextEncoder:
    """Frozen CLIP text encoder.

    prompts: Sequence[str] of length N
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
        # Load lazily inside the class: the text tower alone is 63M params, while
        # CLIPModel would also load the unused vision tower.
        from transformers import CLIPTextModel, CLIPTokenizer

        self._tokenizer = CLIPTokenizer.from_pretrained(str(model_dir))
        self._model = CLIPTextModel.from_pretrained(str(model_dir)).eval()
        self._model.requires_grad_(False)
        self._device = torch.device(device)
        self._dtype = dtype
        self._max_length = int(max_length)
        # Keep weights in fp32 like WanVAE and let autocast handle bf16 compute.
        self._model.to(self._device)
        self._hidden_dim = int(self._model.config.hidden_size)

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
        """Encode prompts to token embeddings [N, max_length, hidden_dim]."""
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
        input_ids = batch["input_ids"].to(self._device)
        attention_mask = batch["attention_mask"].to(self._device)
        with self._autocast():
            hidden = self._model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
        return EncodedText(
            embeddings=hidden.float(),
            attention_mask=attention_mask.bool(),
        )

    def _autocast(self):
        if self._device.type == "cuda" and self._dtype is not torch.float32:
            return torch.amp.autocast("cuda", dtype=self._dtype)
        return contextlib.nullcontext()
