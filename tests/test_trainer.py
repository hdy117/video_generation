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
    build_dit_optimizer,
    build_dit_scheduler,
    build_flow,
    build_model,
)
from vg.sampling.euler import EulerSampler
from vg.training.dit_trainer import DiTTrainer
from vg.training.ema import EMA
from vg.training.evaluator import (
    DiTEvaluator,
    TestLossTracker,
    TrainingEvaluator,
    compute_flow_loss_full,
)
from vg.experiment import (
    evaluate_checkpoint,
    validate_experiment_config,
    validate_experiment_name,
)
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
        patch_size_h=1,
        patch_size_w=1,
        dim=16,
        num_layers=1,
        num_heads=2,
        mlp_ratio=2.0,
        dropout=0.0,
        latent_frames=2,
        latent_height=4,
        latent_width=4,
        pad_to_patch_multiple=True,
        text_dim=512,
        text_max_length=4,
        t_total=25,
    )


def _build_model(config: ModelConfig) -> torch.nn.Module:
    return build_model(config, "dit_custom")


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
    embeds = rng.standard_normal((5, 4, 512)).astype(np.float16)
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
    model = _build_model(model_config)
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


def test_trainer_caps_cpu_threads(tmp_path: Path) -> None:
    previous = torch.get_num_threads()
    torch.set_num_threads(8)
    try:
        _build_trainer(tmp_path)
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(previous)


def test_trainer_cosine_schedule_eta_min(tmp_path: Path) -> None:
    config = _training_config(
        tmp_path, steps=5, warmup_steps=1, learning_rate=3e-4, eta_min=1e-5
    )
    optimizer = build_dit_optimizer(_build_model(_small_model_config()), config)
    scheduler = build_dit_scheduler(optimizer, config)
    lrs: list[float] = []
    for _ in range(5):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()
    assert lrs[0] == pytest.approx(3e-4)
    assert lrs[1] == pytest.approx(3e-4)
    assert lrs[2] > lrs[3] > lrs[4] > 1e-5
    # 再走一步（epoch = steps）衰减到 eta_min
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(1e-5)


def test_trainer_rejects_dataset_smaller_than_batch(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path, num_items=1)
    config = _training_config(tmp_path, batch_size=2)

    with pytest.raises(ValueError, match="fewer than"):
        _build_trainer(tmp_path, config=config, dataset=dataset)


def test_trainer_constant_schedule(tmp_path: Path) -> None:
    config = _training_config(tmp_path, lr_schedule="constant", warmup_steps=1, steps=3)
    optimizer = build_dit_optimizer(_build_model(_small_model_config()), config)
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


def test_experiment_config_validation(tmp_path: Path) -> None:
    # 新规范：eval_every=2000 + checkpoint_every=2000 + sample_every=0
    validate_experiment_config(
        _training_config(
            tmp_path, eval_every=2000, checkpoint_every=2000, sample_every=0
        )
    )
    # 轻量 test loss：test_loss_every=1，子集 = batch_size（0 或 batch_size）
    validate_experiment_config(
        _training_config(
            tmp_path,
            eval_every=2000,
            checkpoint_every=2000,
            sample_every=0,
            test_loss_every=1,
            test_loss_samples=0,
        )
    )
    validate_experiment_config(
        _training_config(
            tmp_path,
            eval_every=2000,
            checkpoint_every=2000,
            sample_every=0,
            test_loss_every=1,
            test_loss_samples=2,  # == batch_size
        )
    )
    with pytest.raises(ValueError, match="test_loss_every"):
        validate_experiment_config(
            _training_config(
                tmp_path,
                eval_every=2000,
                checkpoint_every=2000,
                sample_every=0,
                test_loss_every=2,
            )
        )
    with pytest.raises(ValueError, match="test_loss_samples"):
        validate_experiment_config(
            _training_config(
                tmp_path,
                eval_every=2000,
                checkpoint_every=2000,
                sample_every=0,
                test_loss_every=1,
                test_loss_samples=5,
            )
        )
    # 高频评估实验：允许 eval_every=200（如 exp_007）
    validate_experiment_config(
        _training_config(
            tmp_path,
            eval_every=200,
            checkpoint_every=2000,
            sample_every=0,
            test_loss_every=1,
            test_loss_samples=0,
        )
    )
    # 短实验：允许 checkpoint_every=500（如 exp_008）
    validate_experiment_config(
        _training_config(
            tmp_path,
            eval_every=2000,
            checkpoint_every=500,
            sample_every=0,
        )
    )
    # 中等步数实验：允许 eval_every=1000 + checkpoint_every=1000（如 exp_013 总 4k 步）
    validate_experiment_config(
        _training_config(
            tmp_path,
            eval_every=1000,
            checkpoint_every=1000,
            sample_every=0,
            test_loss_every=1,
            test_loss_samples=0,
        )
    )
    # 旧实验（eval_every=0）保持兼容
    validate_experiment_config(_training_config(tmp_path))
    with pytest.raises(ValueError, match="checkpoint_every"):
        validate_experiment_config(
            _training_config(
                tmp_path, eval_every=2000, checkpoint_every=5000, sample_every=0
            )
        )
    with pytest.raises(ValueError, match="eval_every"):
        validate_experiment_config(
            _training_config(
                tmp_path, eval_every=1500, checkpoint_every=2000, sample_every=0
            )
        )
    with pytest.raises(ValueError, match="sample_every"):
        validate_experiment_config(
            _training_config(
                tmp_path, eval_every=2000, checkpoint_every=2000, sample_every=5000
            )
        )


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
    model = _build_model(model_config).eval()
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
    model = _build_model(_small_model_config()).eval()
    evaluator = DiTEvaluator(
        model, build_flow(), EulerSampler(num_steps=2, guidance_scale=1.0)
    )

    with pytest.raises(ValueError, match="class_index"):
        evaluator.sample_class(dataset.text_cache, 5)


def test_evaluator_with_fake_vae_and_clip(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = _build_model(_small_model_config()).eval()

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


class _FakeVae:
    """最小 VAE 替身：把 latent [B,C,T,H,W] 解码成零视频 [B,3,T,8,8]。"""

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        b, _, t = latent.shape[:3]
        return torch.zeros(b, 3, t, 8, 8)


class _FakeClip:
    """最小 CLIP 替身：图像/文本 embedding 都是常量，CLIPScore 恒为 1.0。"""

    def encode_images(self, frames: list[np.ndarray]) -> torch.Tensor:
        return torch.ones(len(frames), 4) / 2.0

    def encode_texts(self, prompts: list[str]) -> torch.Tensor:
        return torch.ones(len(prompts), 4) / 2.0


def test_checkpoint_store_save_named(tmp_path: Path) -> None:
    store = TorchCheckpointStore(tmp_path / "ckpt")
    path = store.save_named({"step": 5}, "best")

    assert path.name == "best.pt"
    assert store.load(path)["step"] == 5
    with pytest.raises(ValueError, match="invalid checkpoint name"):
        store.save_named({}, "../bad")


def test_trainer_eval_hook_and_best_after_half(tmp_path: Path) -> None:
    eval_calls: list[int] = []
    losses = {2: 0.1, 4: 0.5, 6: 0.3}
    config = _training_config(
        tmp_path, steps=6, checkpoint_every=0, eval_every=2
    )
    trainer, _, store = _build_trainer(tmp_path, config=config)

    def fake_eval(step: int) -> dict[str, float]:
        eval_calls.append(step)
        return {"loss": losses[step], "clip_score": 0.2}

    trainer._on_eval_fn = fake_eval
    trainer.fit()

    # eval_every=2, steps=6 -> eval at 2/4/6；step <= steps/2 不参与 best
    assert eval_calls == [2, 4, 6]
    assert trainer.best_step == 6
    assert trainer.best_loss == pytest.approx(0.3)
    assert trainer.best_checkpoint == "memory/best.pt"
    assert "best" in store.saved_named
    assert store.saved_named["best"]["step"] == 6
    payload = json.loads((tmp_path / "out" / "best.json").read_text())
    assert payload["step"] == 6
    assert payload["loss"] == pytest.approx(0.3)


def test_trainer_eval_hook_runs_on_final_step(tmp_path: Path) -> None:
    eval_calls: list[int] = []
    config = _training_config(
        tmp_path, steps=5, checkpoint_every=0, eval_every=2
    )
    trainer, _, store = _build_trainer(tmp_path, config=config)

    def fake_eval(step: int) -> dict[str, float]:
        eval_calls.append(step)
        return {"loss": 1.0, "clip_score": float("nan")}

    trainer._on_eval_fn = fake_eval
    trainer.fit()

    # step 2/4/5（最后一步即使不是 eval_every 倍数也 eval）
    assert eval_calls == [2, 4, 5]
    # step 4 首次过半，loss 相同不覆盖
    assert trainer.best_step == 4
    assert trainer.best_clip_score is None
    assert "best" in store.saved_named


def test_evaluator_flow_loss_full_deterministic(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = _build_model(_small_model_config()).eval()
    evaluator = DiTEvaluator(
        model, build_flow(), EulerSampler(num_steps=2, guidance_scale=1.0)
    )

    loss_a = evaluator.flow_loss_full(dataset, batch_size=2, seed=0)
    loss_b = evaluator.flow_loss_full(dataset, batch_size=2, seed=0)

    assert np.isfinite(loss_a)
    assert loss_a == pytest.approx(loss_b)


def test_training_evaluator_all_classes_history_and_tb(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = _build_model(_small_model_config()).eval()
    tb_rows = FakeMetricsLogger()
    evaluator = TrainingEvaluator(
        model,
        build_flow(),
        EulerSampler(num_steps=2, guidance_scale=1.0),
        dataset,
        tmp_path / "evals",
        vae=_FakeVae(),  # type: ignore[arg-type]
        clip=_FakeClip(),  # type: ignore[arg-type]
        seed=0,
        loss_batch_size=2,
        device=torch.device("cpu"),
        tb_logger=tb_rows,
    )

    metrics = evaluator(10)

    assert np.isfinite(metrics["loss"])
    assert metrics["clip_score"] == pytest.approx(1.0)
    step_dir = tmp_path / "evals" / "step_000010"
    assert (step_dir / "class_00.mp4").is_file()
    assert (step_dir / "class_01.mp4").is_file()
    report = json.loads((step_dir / "report.json").read_text())
    assert report["step"] == 10
    assert report["num_samples"] == 2  # _make_dataset 有 2 个类
    assert len(report["samples"]) == 2
    history = json.loads((tmp_path / "evals" / "history.json").read_text())
    assert [item["step"] for item in history] == [10]
    assert tb_rows.rows[-1][0] == 10
    assert set(tb_rows.rows[-1][1]) == {"eval/loss", "eval/clip_score"}


def test_training_evaluator_releases_factory_modules_after_eval(
    tmp_path: Path,
) -> None:
    """factory 创建的 VAE/CLIP 评估后释放，下次 eval 重新创建，避免常驻显存 OOM。"""
    dataset = _make_dataset(tmp_path)
    model = _build_model(_small_model_config()).eval()
    vae_calls: list[int] = []
    clip_calls: list[int] = []

    def make_vae() -> _FakeVae:
        vae_calls.append(1)
        return _FakeVae()

    def make_clip() -> _FakeClip:
        clip_calls.append(1)
        return _FakeClip()

    evaluator = TrainingEvaluator(
        model,
        build_flow(),
        EulerSampler(num_steps=2, guidance_scale=1.0),
        dataset,
        tmp_path / "evals",
        vae_factory=make_vae,  # type: ignore[arg-type]
        clip_factory=make_clip,  # type: ignore[arg-type]
        seed=0,
        loss_batch_size=2,
        device=torch.device("cpu"),
        autocast_dtype=torch.bfloat16,
    )

    evaluator(1)
    assert evaluator._vae is None
    assert evaluator._clip is None
    evaluator(2)
    assert len(vae_calls) == 2
    assert len(clip_calls) == 2


def test_evaluate_checkpoint_writes_report(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model_config = _small_model_config()
    model = _build_model(model_config)
    store = TorchCheckpointStore(tmp_path / "ckpt")
    checkpoint_path = store.save({"step": 7, "model": model.state_dict()}, 7)

    report = evaluate_checkpoint(
        checkpoint_path,
        tmp_path / "eval_best",
        model_config=model_config,
        arch="dit_custom",
        test_dataset=dataset,
        vae=_FakeVae(),  # type: ignore[arg-type]
        clip=_FakeClip(),  # type: ignore[arg-type]
        flow=build_flow(),
        sampler=EulerSampler(num_steps=2, guidance_scale=1.0),
        device=torch.device("cpu"),
        seed=0,
    )

    assert report.num_samples == 2
    assert report.clip_score == pytest.approx(1.0)
    payload = json.loads((tmp_path / "eval_best" / "report.json").read_text())
    assert payload["step"] == 7
    assert (tmp_path / "eval_best" / "class_00.mp4").is_file()
    assert (tmp_path / "eval_best" / "class_01.mp4").is_file()


def test_trainer_test_loss_hook_interval_and_final(tmp_path: Path) -> None:
    calls: list[int] = []
    config = _training_config(
        tmp_path, steps=5, checkpoint_every=0, eval_every=0, test_loss_every=2
    )
    trainer, _, _ = _build_trainer(tmp_path, config=config)

    def fake_test_loss(step: int) -> float:
        calls.append(step)
        return 0.5

    trainer._on_test_loss_fn = fake_test_loss
    trainer.fit()

    # test_loss_every=2 -> step 2, 4，以及最后一步 5
    assert calls == [2, 4, 5]


def test_test_loss_tracker_history_tb_and_subset(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = _build_model(_small_model_config())
    model.train()
    tb_rows = FakeMetricsLogger()
    tracker = TestLossTracker(
        model,
        build_flow(),
        dataset,
        tmp_path / "out",
        seed=0,
        num_samples=2,
        device=torch.device("cpu"),
        tb_logger=tb_rows,
    )

    # 子集数据 + 固定 x0/t/xt/target 预置在目标 device 上
    assert tracker._xt.device == torch.device("cpu")
    assert tracker._xt.shape[0] == 2
    assert tracker._t.shape == (2,)
    assert tracker._target.shape == tracker._xt.shape
    assert tracker._text_mask.dtype == torch.bool

    loss_a = tracker(10)
    loss_b = tracker(10)

    assert np.isfinite(loss_a)
    assert loss_a == pytest.approx(loss_b)
    # 调用后恢复 model 训练状态
    assert model.training is True
    # 均匀固定子集，条数=2
    assert tracker.indices is not None
    assert len(tracker.indices) == 2
    assert tracker.num_samples == 2
    history = json.loads(
        (tmp_path / "out" / "test_loss_history.json").read_text()
    )
    assert history == [{"step": 10, "loss": loss_a}]
    assert tb_rows.rows[-1][0] == 10
    assert set(tb_rows.rows[-1][1]) == {"test/loss"}
    assert tb_rows.rows[-1][1]["test/loss"] == pytest.approx(loss_a)


def test_flow_loss_full_with_indices_subset(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    model = _build_model(_small_model_config()).eval()
    evaluator = DiTEvaluator(
        model, build_flow(), EulerSampler(num_steps=2, guidance_scale=1.0)
    )

    loss_full = evaluator.flow_loss_full(dataset, batch_size=2, seed=0)
    loss_subset = evaluator.flow_loss_full(
        dataset, batch_size=2, seed=0, indices=[0, 1]
    )

    assert np.isfinite(loss_full)
    assert np.isfinite(loss_subset)
    assert loss_full == pytest.approx(
        evaluator.flow_loss_full(dataset, batch_size=2, seed=0)
    )


def test_factory_eval_uses_training_classes_only(tmp_path: Path) -> None:
    """训练集只含 class 0/1，则 eval / test loss 也只覆盖 class 0/1。"""
    from vg.config_types import WanVaeConfig
    from vg.factory import build_dit_trainer

    data_dir = tmp_path / "cache"
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((6, *LATENT_SHAPE)).astype(np.float16)
    # train: 只有 class 0/1；test: 额外含 class 2（全量 cache 的类）
    train_labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    test_labels = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    np.save(data_dir.mkdir(exist_ok=True) or data_dir / "latents_train.npy", latents)
    np.save(data_dir / "train_labels.npy", train_labels)
    np.save(data_dir / "latents_test.npy", latents)
    np.save(data_dir / "test_labels.npy", test_labels)
    embeds = rng.standard_normal((7, 4, 512)).astype(np.float16)
    mask = np.ones((7, 4), dtype=np.uint8)
    np.save(data_dir / "text_embeds.npy", embeds)
    np.save(data_dir / "text_mask.npy", mask)
    index = {
        "unconditional_row": 6,
        "class_rows": {"A": [0, 1], "B": [2, 3], "C": [4, 5]},
        "prompts": ["a", "b", "c", "d", "e", "f", ""],
    }
    (data_dir / "text_index.json").write_text(json.dumps(index))

    train_ds = LatentDataset(
        data_dir, split="train", prompt_dropout=0.0, seed=0, labels=[0, 1]
    )
    assert train_ds.class_indices == (0, 1)
    config = _training_config(
        tmp_path, steps=1, checkpoint_every=0, eval_every=1, test_loss_every=1
    )
    trainer = build_dit_trainer(
        config,
        _small_model_config(),
        train_ds,
        torch.device("cpu"),
        wan_vae_config=WanVaeConfig(
            vae_checkpoint=tmp_path / "vae.pth",
            vae_module_path=tmp_path / "vae.py",
        ),
    )

    # eval 回调只覆盖训练用到的 2 个类；test dataset 过滤为 2 类（4 条）
    assert trainer._on_eval_fn is not None
    assert trainer._on_eval_fn.class_indices == (0, 1)
    assert trainer._on_eval_fn.test_dataset.class_indices == (0, 1)
    assert len(trainer._on_eval_fn.test_dataset) == 4
    assert trainer._on_test_loss_fn is not None
    assert trainer._on_test_loss_fn.test_dataset.class_indices == (0, 1)
    assert len(trainer._on_test_loss_fn.test_dataset) == 4


def test_trainer_variable_length_masked_loss(tmp_path: Path) -> None:
    _make_dataset(tmp_path)
    data_dir = tmp_path / "cache"
    # LATENT_SHAPE=(2, 2, 4, 4) -> latent T=2；前两条有效帧=1（padding 1 帧）
    n_items = int(np.load(data_dir / "latents_train.npy", mmap_mode="r").shape[0])
    lengths = np.array([2 if i % 2 == 0 else 1 for i in range(n_items)], dtype=np.int64)
    np.save(data_dir / "latent_lengths_train.npy", lengths)
    dataset = LatentDataset(data_dir, split="train", prompt_dropout=0.0, seed=0)

    class _MaskAwareModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.num_tokens = 1
            self.seen_mask: torch.Tensor | None = None

        def forward(self, x, t, text, text_mask=None, latent_mask=None):
            self.seen_mask = latent_mask
            return x * 0.1 + self.w

    model = _MaskAwareModel()
    config = _training_config(tmp_path, steps=1, batch_size=2, checkpoint_every=0)
    optimizer = build_dit_optimizer(model, config)
    trainer = DiTTrainer(
        config=config,
        model_config=_small_model_config(),
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        scheduler=build_dit_scheduler(optimizer, config),
        ema=EMA(model, decay=0.9),
        flow=build_flow(),
        logger=FakeMetricsLogger(),
        checkpoint=FakeCheckpointStore(),
        device=torch.device("cpu"),
    )

    report = trainer.fit()

    assert np.isfinite(report.last_loss)
    assert model.seen_mask is not None
    assert model.seen_mask.shape == (2, 2)
    assert model.seen_mask.dtype == torch.bool
    assert set(model.seen_mask.sum(dim=1).tolist()) <= {1, 2}


def test_flow_loss_full_handles_variable_test_lengths(tmp_path: Path) -> None:
    _make_dataset(tmp_path)
    data_dir = tmp_path / "cache"
    n_items = int(np.load(data_dir / "latents_test.npy", mmap_mode="r").shape[0])
    lengths = np.array(
        [2 if i % 2 == 0 else 1 for i in range(n_items)], dtype=np.int64
    )
    np.save(data_dir / "latent_lengths_test.npy", lengths)
    dataset = LatentDataset(data_dir, split="test", prompt_dropout=0.0, seed=0)

    class _MaskAwareModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.seen_mask: torch.Tensor | None = None

        def forward(self, x, t, text, text_mask=None, latent_mask=None):
            self.seen_mask = latent_mask
            return x * 0.1 + self.w

    model = _MaskAwareModel()
    loss = compute_flow_loss_full(
        model, build_flow(), dataset, device=torch.device("cpu"), batch_size=2, seed=0
    )

    assert np.isfinite(loss)
    assert model.seen_mask is not None
    assert model.seen_mask.shape == (2, 2)
    assert model.seen_mask.dtype == torch.bool
