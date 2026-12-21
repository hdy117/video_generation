"""预分配环形 buffer 的 KV 缓存（不 cat、不产生显存碎片）。

支持任意前导维度：buffer 形状为 [*lead_dims, n_head, capacity, head_dim]，
例如 [B, n_head, capacity, head_dim] 或 [B, T, n_head, capacity, head_dim]。
用写指针（write_pos）标记下一个写入位置：每步用 index_copy_ 写入新 token，
写满后回绕覆盖最旧 token。读取时用 torch.roll 把最旧 token 排到最前，
返回按时间顺序的 [*lead_dims, n_head, length, head_dim] 视图。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RollingKVCache(nn.Module):
    """固定容量的环形 KV 缓存（支持任意 lead dims）。

    k / v: float [*lead_dims, n_head, capacity, head_dim]（register_buffer，
           non-persistent：不进 state_dict，但随 .to()/.half() 一起迁移）
    get() -> (k, v): float [*lead_dims, n_head, length, head_dim]，按时间升序
    """

    def __init__(
        self,
        n_head: int,
        head_dim: int,
        capacity: int,
        lead_dims: tuple[int, ...] = (),
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if n_head <= 0:
            raise ValueError("n_head must be positive")
        if head_dim <= 0:
            raise ValueError("head_dim must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if any(dim <= 0 for dim in lead_dims):
            raise ValueError("all lead_dims must be positive")

        self.lead_dims: tuple[int, ...] = tuple(int(dim) for dim in lead_dims)
        self.n_head: int = n_head
        self.head_dim: int = head_dim
        self.capacity: int = capacity
        self._dtype: torch.dtype = dtype
        # token 维（length 维）在 [*lead_dims, n_head, length, head_dim] 中的位置
        self._token_dim: int = len(self.lead_dims) + 1

        # non-persistent buffer：模型 .to()/.half() 时会一起迁移，但不写入 state_dict
        shape: tuple[int, ...] = (
            *self.lead_dims,
            n_head,
            capacity,
            head_dim,
        )
        self.register_buffer(
            "k", torch.zeros(shape, dtype=dtype, device=device), persistent=False
        )
        self.register_buffer(
            "v", torch.zeros(shape, dtype=dtype, device=device), persistent=False
        )
        # 下一个写入位置（0..capacity-1）
        self.write_pos: int = 0
        # 当前已缓存的 token 数（<= capacity）
        self.length: int = 0

    def reset(self) -> None:
        """清空缓存：指针与长度归零（不重新分配 buffer）。"""
        self.write_pos = 0
        self.length = 0

    @torch.no_grad()
    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """写入新 chunk 的 k/v。

        k, v: float [*lead_dims, n_head, n_tokens, head_dim]，dtype 必须与 buffer 一致。
        写满后回绕覆盖最旧 token；n_tokens > capacity 时只保留最后 capacity 个。
        """
        self._validate_chunk(k, "k")
        self._validate_chunk(v, "v")
        token_dim: int = self._token_dim
        n_tokens: int = k.shape[token_dim]
        if n_tokens == 0:
            return
        if n_tokens >= self.capacity:
            # chunk 比整个 buffer 还大：只保留最后 capacity 个 token，从头写
            self.k.copy_(k.narrow(token_dim, n_tokens - self.capacity, self.capacity))
            self.v.copy_(v.narrow(token_dim, n_tokens - self.capacity, self.capacity))
            self.write_pos = 0
            self.length = self.capacity
            return

        # 第一段：写到 [write_pos, min(write_pos + n_tokens, capacity))
        first: int = min(n_tokens, self.capacity - self.write_pos)
        positions: torch.Tensor = torch.arange(
            self.write_pos,
            self.write_pos + first,
            device=self.k.device,
        )
        self.k.index_copy_(token_dim, positions, k.narrow(token_dim, 0, first))
        self.v.index_copy_(token_dim, positions, v.narrow(token_dim, 0, first))

        # 第二段：回绕写到 [0, 剩余 token)
        remaining: int = n_tokens - first
        if remaining > 0:
            positions = torch.arange(remaining, device=self.k.device)
            self.k.index_copy_(token_dim, positions, k.narrow(token_dim, first, remaining))
            self.v.index_copy_(token_dim, positions, v.narrow(token_dim, first, remaining))

        self.write_pos = (self.write_pos + n_tokens) % self.capacity
        self.length = min(self.length + n_tokens, self.capacity)

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """按时间顺序返回缓存内容。

        -> (k, v): float [*lead_dims, n_head, length, head_dim]
        长度为 0 时返回空张量 [*lead_dims, n_head, 0, head_dim]。
        """
        token_dim: int = self._token_dim
        if self.length == 0:
            empty: torch.Tensor = self.k.narrow(token_dim, 0, 0)
            return empty, self.v.narrow(token_dim, 0, 0)
        if self.length < self.capacity:
            # 尚未回绕：有效数据在 [0, length)
            return self.k.narrow(token_dim, 0, self.length), self.v.narrow(
                token_dim, 0, self.length
            )
        # 已写满：最旧数据在 write_pos，roll 到最前面得到时间升序
        shift: int = self.write_pos
        if shift == 0:
            return self.k, self.v
        return torch.roll(self.k, shifts=-shift, dims=token_dim), torch.roll(
            self.v, shifts=-shift, dims=token_dim
        )

    def _validate_chunk(self, tensor: torch.Tensor, name: str) -> None:
        # 形状须为 [*lead_dims, n_head, n_tokens, head_dim]，n_tokens 可为任意 >= 0
        expected_ndim: int = len(self.lead_dims) + 3
        lead_ok: bool = tuple(tensor.shape[: len(self.lead_dims)]) == self.lead_dims
        head_ok: bool = (
            tensor.ndim >= 3
            and tensor.shape[len(self.lead_dims)] == self.n_head
            and tensor.shape[-1] == self.head_dim
        )
        if tensor.ndim != expected_ndim or not lead_ok or not head_ok:
            raise ValueError(
                f"{name} must have shape "
                f"[{', '.join(str(d) for d in (*self.lead_dims, self.n_head))}, n_tokens, {self.head_dim}], "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.dtype != self._dtype:
            raise ValueError(
                f"{name} dtype {tensor.dtype} != cache dtype {self._dtype}"
            )
