"""Tests for DiTTrainer, EMA, checkpoint store, metrics, evaluator (fake logger/checkpoint)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vg.config_types import ModelConfig, TrainingConfig
from vg.data.dataset import LatentDataset
from vg.factory import (
    build_dit,
    build_dit_optimizer,
    build_dit_scheduler,
    build_flow,
)
from vg.models.dit import DiT
from vg.sampling.euler import EulerSampler
from vg.training.dit_trainer import DiTTrainer
from vg.training.ema import EMA
from vg.training.evaluator import DiTEvaluator
from vg.experiment import validate_experiment_name
from vg.utils.checkpoint import TorchCheckpointStore
from vg.utils.metrics import (
    CompositeMetricsLogger,
    CsvMetricsLogger,
    TensorBoardMetricsLogger,
    psnr,
    ssim,
)
from fakes import FakeCheckpointStore, FakeMetricsLogger

LATENT_SHAPE: tuple[int, ...] = (2, 2, 4, 4)


def _small_model_config() -> ModelConfig:
    return ModelConfig(
        in_channels=2,
        patch_size_t=1,
        patch_size_h=2,
        patch_size_w=2,
        dim=16,
        num_layers=1,
        num_heads=2,
        mlp_ratio=2.0,
        dropout=0.0,
        latent_frames=2,
        latent_height=4,
        latent_width=4,
        pad_to_patch_multiple=True,
        text_dim=8,
        text_max_length=4,
    )


def _make_dataset(tmp_path: Path, num_items: int = 6) -> LatentDataset:
    data_dir = tmp_path / "cache"
    data_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((num_items, *LATENT_SHAPE)).astype(np.float16)
    labels = np.array([i % 2 for i in range(num_items)], dtype=np.int64)
    np.save(data_dir / "latents_train.npy", latents)
    np.save(data_dir / "train_labels.npy", labels)
    np.save(data_dir / "latents_test.npy", latents)
    np.save(data_dir / "test_labels.npy", labels)
    embeds = rng.standard_normal((5, 4, 8)).astype(np.float16)
    mask = np.ones((5, 4), dtype=np.uint8)
    mask[:, 2:] = 0
    np.save(data_dir / "text_embeds.npy", embeds)
    np.save(data_dir / "text_mask.npy", mask)
    index = {
        "unconditional_row": 4,
        "class_rows": {"A": [0, 1], "B": [2, 3]},
        "prompts": ["a", "b", "c", "d", ""],
    }
    (data_dir / "text_index.json").write_text(json.dumps(index))
    return LatentDataset(data_dir, split="train", prompt_dropout=0.0, seed=0)


def _training_config(tmp_path: Path, **overrides: object) -> TrainingConfig:
    defaults: dict[str, object] = {
        "run_name": "test",
        "output_dir": tmp_path / "out",
        "data_dir": tmp_path / "cache",
        "model_config": tmp_path / "model.json",
        "batch_size": 2,
        "steps": 3,
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "lr_schedule": "cosine",
        "precision": "fp32",
        "ema_decay": 0.9,
        "checkpoint_every": 2,
        "prompt_dropout": 0.0,
        "device": "cpu",
    }
    defaults.update(overrides)
    return TrainingConfig(**defaults)  # type: ignore[arg-type]


def _build_trainer(
    tmp_path: Path,
    *,
    config: TrainingConfig | None = None,
    dataset: LatentDataset | None = None,
    checkpoint: FakeCheckpointStore | None = None,
) -> tuple[DiTTrainer, FakeMetricsLogger, FakeCheckpointStore]:
    config = config or _training_config(tmp_path)
    dataset = dataset or _make_dataset(tmp_path)
    model_config = _small_model_config()
    torch.manual_seed(0)
    model = build_dit(model_config)
    optimizer = build_dit_optimizer(model, config)
    scheduler = build_dit_scheduler(optimizer, config)
    logger = FakeMetricsLogger()
    store = checkpoint or FakeCheckpointStore()
    trainer = DiTTrainer(
        config=config,
        model_config=model_config,
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        scheduler=scheduler,
        ema=EMA(model, decay=config.ema_decay),
        flow=build_flow(),
        logger=logger,
        checkpoint=store,
        device=torch.device("cpu"),
    )
    return trainer, logger, store


def test_trainer_fit_logs_metrics_and_saves_checkpoints(tmp_path: Path) -> None:
    trainer, logger, store = _build_trainer(tmp_path)

    report = trainer.fit()

    assert report.steps_completed == 3
    assert logger.closed is True
    assert [step for step, _ in logger.rows] == [1, 2, 3]
    for _, metrics in logger.rows:
        assert set(metrics) == {
            "loss", "grad_norm", "lr", "step_time_s", "peak_vram_mb"
        }
        assert np.isfinite(metrics["loss"])
    # checkpoint_every=2 且最后一步也保存
    assert set(store.saved) == {2, 3}
    assert report.last_checkpoint == str(Path("memory/step_3.pt"))


def test_trainer_resumes_from_checkpoint(tmp_path: Path) -> None:
    first, _, store = _build_trainer(tmp_path)
    first.fit()
    resume_path = Path("memory/step_2.pt")
    config = _training_config(tmp_path, resume_from=resume_path)
    second, logger, store2 = _build_trainer(tmp_path, config=config, checkpoint=store)

    report = second.fit()

    # 从 step 2 恢复：只跑 step 3
    assert report.steps_completed == 1
    assert [step for step, _ in logger.rows] == [3]
    assert set(store2.saved) == {2, 3}


def test_trainer_scheduler_warmup_and_cosine(tmp_path: Path) -> None:
    config = _training_config(tmp_path, steps=4, warmup_steps=2)
    trainer, _, _ = _build_trainer(tmp_path, config=config)
    lrs: list[float] = []
    trainer.fit()
    # 直接用 scheduler 的 lr_lambda 验证调度形状
    optimizer = build_dit_optimizer(trainer.model, config)
    scheduler = build_dit_scheduler(optimizer, config)
    for _ in range(4):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()
    # warmup 2 步：0.5x -> 1.0x；之后 cosine 从 1.0x 下降到 0
    assert lrs[0] == pytest.approx(config.learning_rate * 0.5)
    assert lrs[1] == pytest.approx(config.learning_rate * 1.0)
    assert lrs[2] == pytest.approx(config.learning_rate * 1.0)
    assert lrs[3] == pytest.approx(config.learning_rate * 0.5)


def test_trainer_rejects_dataset_smaller_than_batch(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path, num_items=1)
    config = _training_config(tmp_path, batch_size=2)

    with pytest.raises(ValueError, match="fewer than"):
        _build_trainer(tmp_path, config=config, dataset=dataset)


def test_trainer_constant_schedule(tmp_path: Path) -> None:
    config = _training_config(tmp_path, lr_schedule="constant", warmup_steps=1, steps=3)
    optimizer = build_dit_optimizer(build_dit(_small_model_config()), config)
    scheduler = build_dit_scheduler(optimizer, config)
    lrs: list[float] = []
    for _ in range(3):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()
    assert lrs[1] == pytest.approx(config.learning_rate)


def test_ema_tracks_shadow_and_copies_back(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 2)
    ema = EMA(model, decay=0.5)
    before = model.weight.detach().clone()

    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)

    # shadow = 0.5 * old + 0.5 * new = old + 0.5
    assert torch.allclose(ema.shadow["weight"], before + 0.5, atol=1e-6)
    ema.copy_to(model)
    assert torch.allclose(model.weight, before + 0.5, atol=1e-6)


def test_ema_state_dict_roundtrip() -> None:
    model = torch.nn.Linear(2, 2)
    ema = EMA(model, decay=0.9)
    state = ema.state_dict()

    other = EMA(torch.nn.Linear(2, 2), decay=0.9)
    other.load_state_dict(state)

    assert torch.equal(other.shadow["weight"], state["weight"])
    with pytest.raises(ValueError, match="decay"):
        EMA(model, decay=1.0)


def test_torch_checkpoint_store_save_load_latest(tmp_path: Path) -> None:
    store = TorchCheckpointStore(tmp_path / "ckpt")

    assert store.latest() is None
    path = store.save({"step": 5, "x": torch.ones(2)}, 5)
    store.save({"step": 10, "x": torch.zeros(2)}, 10)

    assert path.name == "step_5.pt"
    assert store.latest() == tmp_path / "ckpt" / "step_10.pt"
    state = store.load(path)
    assert state["step"] == 5
    assert torch.equal(state["x"], torch.ones(2))
    with pytest.raises(FileNotFoundError):
        store.load(tmp_path / "missing.pt")


def test_csv_metrics_logger_writes_header_and_rows(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    logger = CsvMetricsLogger(path)
    logger.log(1, {"loss": 1.5, "lr": 1e-4})
    logger.log(2, {"loss": 1.25, "lr": 2e-4})
    logger.close()

    lines = path.read_text().strip().splitlines()
    assert lines[0] == "step,loss,lr"
    assert lines[1].startswith("1,") and lines[2].startswith("2,")


def test_composite_and_tensorboard_metrics_logger(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    tb_dir = tmp_path / "tensorboard"
    logger = CompositeMetricsLogger(
        [CsvMetricsLogger(csv_path), TensorBoardMetricsLogger(tb_dir)]
    )
    logger.log(1, {"loss": 1.5, "lr": 1e-4})
    logger.log(2, {"loss": 1.25, "lr": 2e-4})
    logger.close()

    lines = csv_path.read_text().strip().splitlines()
    assert lines[0] == "step,loss,lr"
    assert len(lines) == 3
    event_files = list(tb_dir.glob("events.out.tfevents.*"))
    assert len(event_files) == 1
    assert event_files[0].stat().st_size > 0


def test_experiment_name_validation() -> None:
    valid = Path("experiments/exp_001_dit_custom_overfit_clip8_bs8_2k.json")
    validate_experiment_name(
        valid, Path("outputs/exp_001_dit_custom_overfit_clip8_bs8_2k")
    )
    with pytest.raises(ValueError, match="exp_"):
        validate_experiment_name(
            Path("experiments/baseline.json"), Path("outputs/exp_001_baseline")
        )
    with pytest.raises(ValueError, match="same as config"):
        validate_experiment_name(
            valid, Path("outputs/exp_002_other")
        )
    with pytest.raises(ValueError, match="under outputs"):
        validate_experiment_name(
            valid, Path("exp_001_dit_custom_overfit_clip8_bs8_2k")
        )


def test_psnr_and_ssim_identity_and_range() -> None:
    video = torch.rand(2, 3, 4, 8, 8) * 2 - 1

    assert psnr(video, video) == float("inf")
    assert ssim(video, video) == pytest.approx(1.0, abs=1e-4)
    noisy = (video + 0.1).clamp(-1, 1)
    assert 0.0 < psnr(noisy, video) < 100.0
    assert 0.0 < ssim(noisy, video) < 1.0


def test_evaluator_flow_loss_and_sample_without_vae(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model_config = _small_model_config()
    model = build_dit(model_config).eval()
    evaluator = DiTEvaluator(
        model,
        build_flow(),
        EulerSampler(num_steps=2, guidance_scale=1.0),
        device=torch.device("cpu"),
    )

    loss = evaluator.flow_loss(dataset, batch_size=2, num_batches=2, seed=0)
    report = evaluator.evaluate(
        dataset, class_indices=[0, 1], seed=0, loss_batches=1, loss_batch_size=2
    )

    assert np.isfinite(loss)
    assert report.num_samples == 2
    assert [item.class_index for item in report.samples] == [0, 1]
    assert report.samples[0].prompt == "a"
    assert np.isnan(report.clip_score)


def test_evaluator_sample_class_rejects_bad_class(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = build_dit(_small_model_config()).eval()
    evaluator = DiTEvaluator(
        model, build_flow(), EulerSampler(num_steps=2, guidance_scale=1.0)
    )

    with pytest.raises(ValueError, match="class_index"):
        evaluator.sample_class(dataset.text_cache, 5)


def test_evaluator_with_fake_vae_and_clip(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = build_dit(_small_model_config()).eval()

    class _FakeVae:
        def decode(self, latent: torch.Tensor) -> torch.Tensor:
            # [B, C, T, H, W] -> [B, 3, T, 8, 8]
            b, _, t = latent.shape[:3]
            return torch.zeros(b, 3, t, 8, 8)

    class _FakeClip:
        def encode_images(self, frames: list[np.ndarray]) -> torch.Tensor:
            return torch.ones(len(frames), 4) / 2.0

        def encode_texts(self, prompts: list[str]) -> torch.Tensor:
            return torch.ones(len(prompts), 4) / 2.0

    evaluator = DiTEvaluator(
        model,
        build_flow(),
        EulerSampler(num_steps=2, guidance_scale=1.0),
        vae=_FakeVae(),  # type: ignore[arg-type]
        clip=_FakeClip(),  # type: ignore[arg-type]
    )
    video_path = tmp_path / "sample.mp4"

    result = evaluator.sample_class(
        dataset.text_cache, 0, seed=0, video_path=video_path
    )

    assert result.clip_score == pytest.approx(1.0)
    assert video_path.is_file()


def test_trainer_calls_sample_hook_every_sample_every(tmp_path: Path) -> None:
    calls: list[int] = []
    config = _training_config(
        tmp_path, steps=4, checkpoint_every=0, sample_every=2
    )
    trainer, _, _ = _build_trainer(tmp_path, config=config)
    trainer._on_sample_fn = calls.append

    trainer.fit()

    # sample_every=2 -> step 2, 4；sample_every=0 时完全不调用
    assert calls == [2, 4]

    calls.clear()
    config_off = _training_config(
        tmp_path, steps=4, checkpoint_every=0, sample_every=0
    )
    trainer_off, _, _ = _build_trainer(tmp_path, config=config_off)
    trainer_off._on_sample_fn = calls.append
    trainer_off.fit()
    assert calls == []
