import torch
import torch.nn as nn
import torch.nn.functional as F
from vg.models import SelfAttentionFast, CrossAttentionFast, AdalnCustom


class DiTCustom(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        n_head: int = 8,
        n_kv_head: int = 8,
        n_layer: int = 7,
        is_causal: bool = False,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
        T_total: int = 25,
    ):
        super().__init__()

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.n_layer: int = n_layer
        self.T_total: int = T_total

        # pre check
        if self.n_head <= 0:
            raise ValueError("n_head must be greater than 0")
        if self.n_kv_head <= 0:
            raise ValueError("n_kv_head must be greater than 0")
        if self.n_layer <= 0:
            raise ValueError("n_layer must be greater than 0")
        if self.d_model <= 0:
            raise ValueError("d_model must be greater than 0")

        # attention blocks
        self.attn_blocks = nn.ModuleList(
            SelfAttentionFast(
                d_model=d_model,
                n_head=n_head,
                n_kv_head=n_kv_head,
                is_causal=is_causal,
                max_kv_cache=max_kv_cache,
                drop_out=drop_out,
                ffn_factor=ffn_factor,
            )
            for i in range(self.n_layer)
        )

        # conv3d proj
        self.patchify_fn = nn.Sequential(
            [
                nn.Conv3d(
                    in_channels=16,
                    out_channels=self.d_model,
                    kernel_size=[1, 2, 2],
                    stride=[1, 2, 2],
                ),
                nn.BatchNorm3d(num_features=self.d_model),
                nn.GELU(),
            ]
        )

        # modulate of step T
        self.t_embedding_fn = nn.Embedding(
            num_embeddings=self.T_total,
            embedding_dim=self.d_model,
        )
        self.modulate_step_fn: AdalnCustom = AdalnCustom(
            cond_in_dim=self.d_model,
            cond_out_dim=self.d_model,
        )

        # modulate of text
        self.text_embedding_fn = nn.Linear(
            in_features=77,
            out_features=self.d_model,
        )
        self.modulate_text_fn: AdalnCustom = AdalnCustom(
            cond_in_dim=self.d_model,
            cond_out_dim=self.d_model,
        )

    def _pre_check_(self, x: torch.Tensor) -> bool:
        return True

    def forward(
        self, x: torch.Tensor, T: torch.Tensor, text: torch.Tensor
    ) -> torch.Tensor:

        # expect x dim to be [batch, channel, t, h, w]
        if x.ndim != 5:
            raise ValueError(
                f"x dim must be [batch, channel, t, h, w], but got {x.shape}"
            )
        x_shape: torch.Size = x.shape
        batch: int = x_shape[0]
        channel: int = x_shape[1]
        t: int = x_shape[2]
        h: int = x_shape[3]
        w: int = x_shape[4]

        # conv3d proj, [batch, d_model, t, h/2, w/2]
        x_patch: torch.Tensor = self.patchify_fn(x)
        n_tokens: int = t * (h // 2) * (w // 2)

        # input x sequence, [batch, n_token, d_model]
        x_seq: torch.Tensor = x_patch.view(batch, self.d_model, n_tokens).transpose(
            -2, -1
        )

        # step T modulate
        t = T.view(batch, 1, 1)
        t_embed = self.t_embedding_fn(t)
        t_modulate = self.modulate_step_fn.modulate(t_embed)

        # text modulate
        text_embedding = self.text_embedding_fn(t)
        text_modulate = self.modulate_step_fn.modulate(text_embedding)

        # dit
        for i in range(self.n_layer):
            attn_blk: SelfAttentionFast = self.attn_blocks[i]
            x_seq: torch.Tensor = x_seq + t_modulate + text_modulate
            x_seq = attn_blk.forward(x_seq)

        return x_seq
