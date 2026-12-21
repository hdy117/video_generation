"""Tests for the Wan2.1 VAE adapter, config, and factory wiring."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from vidgen.config import WanVaeConfig, load_wan_vae_config
from vidgen.factory import build_wan_vae
from vidgen.models.wan_vae import (
    WanVaeAdapter,
    load_wan_vae_module,
    resolve_dtype,
)

WAN_VAE_MODULE_PATH = Path("vae/wan2.1/wan/modules/vae.py")
WAN_VAE_CHECKPOINT = Path("vae/wan2.1/ckpt/Wan2.1_VAE.pth")


@pytest.fixture(scope="module")
def tiny_adapter() -> WanVaeAdapter:
    """Adapter around a tiny randomly initialized real WanVAE_ on CPU."""
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    module = load_wan_vae_module(WAN_VAE_MODULE_PATH)
    model = module.WanVAE_(
        dim=4,
        z_dim=16,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
    )
    scale = [
        torch.zeros(16, dtype=torch.float32),
        torch.ones(16, dtype=torch.float32),
    ]
    return WanVaeAdapter(model, scale, device="cpu", dtype=torch.float32)


def test_load_wan_vae_config_builds_dataclass(tmp_path: Path) -> None:
    config_path = tmp_path / "wan_vae.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "vae_checkpoint": "ckpt/Wan2.1_VAE.pth",
                "vae_module_path": "wan/modules/vae.py",
                "z_dim": 16,
                "device": "cuda",
                "dtype": "float32",
            }
        )
    )

    config = load_wan_vae_config(config_path)

    assert isinstance(config, WanVaeConfig)
    assert config.vae_checkpoint == Path("ckpt/Wan2.1_VAE.pth")
    assert config.vae_module_path == Path("wan/modules/vae.py")
    assert config.z_dim == 16
    assert config.device == "cuda"
    assert config.dtype == "float32"


def test_load_wan_vae_config_applies_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "wan_vae.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "vae_checkpoint": "ckpt/Wan2.1_VAE.pth",
                "vae_module_path": "wan/modules/vae.py",
            }
        )
    )

    config = load_wan_vae_config(config_path)

    assert config.z_dim == 16
    assert config.device == "cuda"
    assert config.dtype == "bfloat16"


def test_load_wan_vae_config_rejects_missing_checkpoint(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        yaml.safe_dump({"vae_module_path": "wan/modules/vae.py"})
    )

    with pytest.raises(ValueError, match="vae_checkpoint"):
        load_wan_vae_config(config_path)


def test_load_wan_vae_config_rejects_unknown_dtype(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "vae_checkpoint": "ckpt/Wan2.1_VAE.pth",
                "vae_module_path": "wan/modules/vae.py",
                "dtype": "int8",
            }
        )
    )

    with pytest.raises(ValueError, match="dtype"):
        load_wan_vae_config(config_path)


def test_load_wan_vae_config_rejects_non_positive_z_dim(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "vae_checkpoint": "ckpt/Wan2.1_VAE.pth",
                "vae_module_path": "wan/modules/vae.py",
                "z_dim": 0,
            }
        )
    )

    with pytest.raises(ValueError, match="z_dim"):
        load_wan_vae_config(config_path)


def test_resolve_dtype_maps_names() -> None:
    assert resolve_dtype("float32") is torch.float32
    assert resolve_dtype("float16") is torch.float16
    assert resolve_dtype("bfloat16") is torch.bfloat16


def test_resolve_dtype_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="dtype"):
        resolve_dtype("int8")


def test_load_wan_vae_module_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_wan_vae_module(tmp_path / "missing_vae.py")


def test_encode_output_shape(tiny_adapter: WanVaeAdapter) -> None:
    video = torch.zeros(2, 3, 9, 16, 24)

    latent = tiny_adapter.encode(video)

    # T=9 -> (9 - 1) // 4 + 1 = 3; H/8=2; W/8=3
    assert latent.shape == (2, 16, 3, 2, 3)
    assert latent.dtype == torch.float32
    assert latent.device.type == "cpu"


def test_decode_output_shape(tiny_adapter: WanVaeAdapter) -> None:
    latent = torch.randn(2, 16, 3, 2, 3)

    video = tiny_adapter.decode(latent)

    # 4 * 3 - 3 = 9; 8 * 2 = 16; 8 * 3 = 24
    assert video.shape == (2, 3, 9, 16, 24)
    assert video.dtype == torch.float32
    assert video.min() >= -1.0
    assert video.max() <= 1.0


def test_encode_decode_round_trip_preserves_shape(
    tiny_adapter: WanVaeAdapter,
) -> None:
    video = torch.rand(1, 3, 5, 8, 8) * 2 - 1

    latent = tiny_adapter.encode(video)
    recon = tiny_adapter.decode(latent)

    assert latent.shape == (1, 16, 2, 1, 1)
    assert recon.shape == (1, 3, 5, 8, 8)


def test_encode_accepts_single_frame(tiny_adapter: WanVaeAdapter) -> None:
    video = torch.rand(1, 3, 1, 8, 8) * 2 - 1

    latent = tiny_adapter.encode(video)

    assert latent.shape == (1, 16, 1, 1, 1)


def test_encode_rejects_temporal_length_not_4k_plus_1(
    tiny_adapter: WanVaeAdapter,
) -> None:
    # T=50 is the dataset length; Wan2.1 would silently drop frame 50.
    video = torch.zeros(1, 3, 50, 16, 24)

    with pytest.raises(ValueError, match="T % 4 == 1"):
        tiny_adapter.encode(video)


def test_encode_rejects_spatial_size_not_divisible_by_8(
    tiny_adapter: WanVaeAdapter,
) -> None:
    video = torch.zeros(1, 3, 5, 12, 24)

    with pytest.raises(ValueError, match="divisible by 8"):
        tiny_adapter.encode(video)


def test_encode_rejects_wrong_channel_count(tiny_adapter: WanVaeAdapter) -> None:
    video = torch.zeros(1, 4, 5, 16, 24)

    with pytest.raises(ValueError, match=r"\[B, 3, T, H, W\]"):
        tiny_adapter.encode(video)


def test_encode_rejects_wrong_rank(tiny_adapter: WanVaeAdapter) -> None:
    video = torch.zeros(3, 5, 16, 24)

    with pytest.raises(ValueError, match=r"\[B, 3, T, H, W\]"):
        tiny_adapter.encode(video)


def test_decode_rejects_wrong_latent_channels(
    tiny_adapter: WanVaeAdapter,
) -> None:
    latent = torch.randn(1, 8, 2, 1, 1)

    with pytest.raises(ValueError, match=r"\[B, 16, T, H, W\]"):
        tiny_adapter.decode(latent)


def test_decode_rejects_wrong_rank(tiny_adapter: WanVaeAdapter) -> None:
    latent = torch.randn(16, 2, 1, 1)

    with pytest.raises(ValueError, match=r"\[B, 16, T, H, W\]"):
        tiny_adapter.decode(latent)


@pytest.mark.skipif(
    not (
        WAN_VAE_MODULE_PATH.is_file()
        and WAN_VAE_CHECKPOINT.is_file()
        and torch.cuda.is_available()
    ),
    reason="Wan2.1 VAE checkpoint or CUDA not available",
)
def test_real_checkpoint_round_trip_at_dataset_resolution() -> None:
    config = WanVaeConfig(
        vae_checkpoint=WAN_VAE_CHECKPOINT,
        vae_module_path=WAN_VAE_MODULE_PATH,
        device="cuda",
    )
    adapter = build_wan_vae(config)
    torch.manual_seed(0)
    video = torch.rand(1, 3, 49, 120, 160, device="cuda") * 2 - 1

    latent = adapter.encode(video)
    recon = adapter.decode(latent)

    assert latent.shape == (1, 16, 13, 15, 20)
    assert torch.isfinite(latent).all()
    assert recon.shape == (1, 3, 49, 120, 160)
    assert recon.min() >= -1.0
    assert recon.max() <= 1.0
