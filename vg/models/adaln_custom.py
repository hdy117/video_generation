import torch
import torch.nn as nn


class AdalnCustom(nn.Module):
    def __init__(self, cond_in_dim: int, cond_out_dim: int):
        super().__init__()

        self.cond_in_dim: int = cond_in_dim
        self.cond_out_dim: int = cond_out_dim

        # pre check
        if self.cond_in_dim <= 0:
            raise ValueError("cond_in_dim must be greater than 0")

        if self.cond_out_dim <= 0:
            raise ValueError("cond_out_dim must be greater than 0")

        # scale and shift
        self.scale_fn = nn.Linear(
            in_features=self.cond_in_dim,
            out_features=self.cond_out_dim,
        )
        self.shift_fn = nn.Linear(
            in_features=self.cond_in_dim,
            out_features=self.cond_out_dim,
        )
        # layer norm without affine
        self.ln_fn = nn.LayerNorm(
            normalized_shape=self.cond_out_dim,
            elementwise_affine=False,
        )

        # proj of condition from input to output
        self.cond_fn = nn.Linear(
            in_features=self.cond_in_dim,
            out_features=self.cond_out_dim,
        )

        # init params set to 0.0
        nn.init.zeros_(self.scale_fn.weight)
        nn.init.zeros_(self.scale_fn.bias)
        nn.init.zeros_(self.shift_fn.weight)
        nn.init.zeros_(self.shift_fn.bias)

    def modulate(self, x: torch.Tensor, raw_cond: torch.Tensor) -> torch.Tensor:
        norm_x: torch.Tensor = self.ln_fn(x)
        cond: torch.Tensor = self.cond_fn(raw_cond)
        scale: torch.Tensor = self.scale_fn(cond)
        shift: torch.Tensor = self.shift_fn(cond)
        out = (1.0 + scale) * norm_x + shift
        return out
