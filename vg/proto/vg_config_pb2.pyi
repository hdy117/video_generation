from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor
DTYPE_UNSPECIFIED: DType
LR_SCHEDULE_UNSPECIFIED: LRSchedule
PRECISION_UNSPECIFIED: Precision
bf16: Precision
bfloat16: DType
constant: LRSchedule
cosine: LRSchedule
float16: DType
float32: DType
fp16: Precision
fp32: Precision

class ClipTextConfig(_message.Message):
    __slots__ = ["device", "dtype", "max_length", "model_dir"]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    MAX_LENGTH_FIELD_NUMBER: _ClassVar[int]
    MODEL_DIR_FIELD_NUMBER: _ClassVar[int]
    device: str
    dtype: DType
    max_length: int
    model_dir: str
    def __init__(self, model_dir: _Optional[str] = ..., max_length: _Optional[int] = ..., device: _Optional[str] = ..., dtype: _Optional[_Union[DType, str]] = ...) -> None: ...

class DataConfig(_message.Message):
    __slots__ = ["dataset", "preprocess"]
    DATASET_FIELD_NUMBER: _ClassVar[int]
    PREPROCESS_FIELD_NUMBER: _ClassVar[int]
    dataset: DatasetConfig
    preprocess: PreprocessConfig
    def __init__(self, dataset: _Optional[_Union[DatasetConfig, _Mapping]] = ..., preprocess: _Optional[_Union[PreprocessConfig, _Mapping]] = ...) -> None: ...

class DatasetConfig(_message.Message):
    __slots__ = ["allow_patterns", "raw_dir", "repo_id"]
    ALLOW_PATTERNS_FIELD_NUMBER: _ClassVar[int]
    RAW_DIR_FIELD_NUMBER: _ClassVar[int]
    REPO_ID_FIELD_NUMBER: _ClassVar[int]
    allow_patterns: _containers.RepeatedScalarFieldContainer[str]
    raw_dir: str
    repo_id: str
    def __init__(self, repo_id: _Optional[str] = ..., raw_dir: _Optional[str] = ..., allow_patterns: _Optional[_Iterable[str]] = ...) -> None: ...

class LatentCacheConfig(_message.Message):
    __slots__ = ["batch_size", "encode_frames", "output_dir", "save_dtype", "source_dir", "splits", "text", "vae"]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    ENCODE_FRAMES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_DIR_FIELD_NUMBER: _ClassVar[int]
    SAVE_DTYPE_FIELD_NUMBER: _ClassVar[int]
    SOURCE_DIR_FIELD_NUMBER: _ClassVar[int]
    SPLITS_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    VAE_FIELD_NUMBER: _ClassVar[int]
    batch_size: int
    encode_frames: int
    output_dir: str
    save_dtype: DType
    source_dir: str
    splits: _containers.RepeatedScalarFieldContainer[str]
    text: ClipTextConfig
    vae: WanVaeConfig
    def __init__(self, source_dir: _Optional[str] = ..., output_dir: _Optional[str] = ..., splits: _Optional[_Iterable[str]] = ..., encode_frames: _Optional[int] = ..., batch_size: _Optional[int] = ..., save_dtype: _Optional[_Union[DType, str]] = ..., vae: _Optional[_Union[WanVaeConfig, _Mapping]] = ..., text: _Optional[_Union[ClipTextConfig, _Mapping]] = ...) -> None: ...

class ModelConfig(_message.Message):
    __slots__ = ["dim", "dropout", "grad_checkpoint", "in_channels", "latent_frames", "latent_height", "latent_width", "mlp_ratio", "n_kv_head", "num_heads", "num_layers", "pad_to_patch_multiple", "patch_size_h", "patch_size_t", "patch_size_w", "t_total", "text_dim", "text_max_length"]
    DIM_FIELD_NUMBER: _ClassVar[int]
    DROPOUT_FIELD_NUMBER: _ClassVar[int]
    GRAD_CHECKPOINT_FIELD_NUMBER: _ClassVar[int]
    IN_CHANNELS_FIELD_NUMBER: _ClassVar[int]
    LATENT_FRAMES_FIELD_NUMBER: _ClassVar[int]
    LATENT_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    LATENT_WIDTH_FIELD_NUMBER: _ClassVar[int]
    MLP_RATIO_FIELD_NUMBER: _ClassVar[int]
    NUM_HEADS_FIELD_NUMBER: _ClassVar[int]
    NUM_LAYERS_FIELD_NUMBER: _ClassVar[int]
    N_KV_HEAD_FIELD_NUMBER: _ClassVar[int]
    PAD_TO_PATCH_MULTIPLE_FIELD_NUMBER: _ClassVar[int]
    PATCH_SIZE_H_FIELD_NUMBER: _ClassVar[int]
    PATCH_SIZE_T_FIELD_NUMBER: _ClassVar[int]
    PATCH_SIZE_W_FIELD_NUMBER: _ClassVar[int]
    TEXT_DIM_FIELD_NUMBER: _ClassVar[int]
    TEXT_MAX_LENGTH_FIELD_NUMBER: _ClassVar[int]
    T_TOTAL_FIELD_NUMBER: _ClassVar[int]
    dim: int
    dropout: float
    grad_checkpoint: bool
    in_channels: int
    latent_frames: int
    latent_height: int
    latent_width: int
    mlp_ratio: float
    n_kv_head: int
    num_heads: int
    num_layers: int
    pad_to_patch_multiple: bool
    patch_size_h: int
    patch_size_t: int
    patch_size_w: int
    t_total: int
    text_dim: int
    text_max_length: int
    def __init__(self, in_channels: _Optional[int] = ..., patch_size_t: _Optional[int] = ..., patch_size_h: _Optional[int] = ..., patch_size_w: _Optional[int] = ..., dim: _Optional[int] = ..., num_layers: _Optional[int] = ..., num_heads: _Optional[int] = ..., mlp_ratio: _Optional[float] = ..., dropout: _Optional[float] = ..., latent_frames: _Optional[int] = ..., latent_height: _Optional[int] = ..., latent_width: _Optional[int] = ..., pad_to_patch_multiple: bool = ..., text_dim: _Optional[int] = ..., text_max_length: _Optional[int] = ..., n_kv_head: _Optional[int] = ..., grad_checkpoint: bool = ..., t_total: _Optional[int] = ...) -> None: ...

class PreprocessConfig(_message.Message):
    __slots__ = ["batch_size", "frame_height", "frame_width", "num_frames", "output_dir", "prefer_min_duration_s", "preview_clips", "save_clip_files", "seed", "target_fps"]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    FRAME_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    FRAME_WIDTH_FIELD_NUMBER: _ClassVar[int]
    NUM_FRAMES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_DIR_FIELD_NUMBER: _ClassVar[int]
    PREFER_MIN_DURATION_S_FIELD_NUMBER: _ClassVar[int]
    PREVIEW_CLIPS_FIELD_NUMBER: _ClassVar[int]
    SAVE_CLIP_FILES_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    TARGET_FPS_FIELD_NUMBER: _ClassVar[int]
    batch_size: int
    frame_height: int
    frame_width: int
    num_frames: int
    output_dir: str
    prefer_min_duration_s: float
    preview_clips: int
    save_clip_files: bool
    seed: int
    target_fps: float
    def __init__(self, output_dir: _Optional[str] = ..., target_fps: _Optional[float] = ..., num_frames: _Optional[int] = ..., frame_width: _Optional[int] = ..., frame_height: _Optional[int] = ..., prefer_min_duration_s: _Optional[float] = ..., seed: _Optional[int] = ..., batch_size: _Optional[int] = ..., preview_clips: _Optional[int] = ..., save_clip_files: bool = ...) -> None: ...

class TrainingConfig(_message.Message):
    __slots__ = ["batch_size", "beta1", "beta2", "checkpoint_every", "data_dir", "device", "ema_decay", "eta_min", "eval_every", "grad_clip", "learning_rate", "lr_schedule", "model_config", "output_dir", "precision", "prompt_dropout", "resume_from", "run_name", "sample_every", "seed", "steps", "test_loss_every", "test_loss_samples", "warmup_steps", "weight_decay"]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    BETA1_FIELD_NUMBER: _ClassVar[int]
    BETA2_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_EVERY_FIELD_NUMBER: _ClassVar[int]
    DATA_DIR_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    EMA_DECAY_FIELD_NUMBER: _ClassVar[int]
    ETA_MIN_FIELD_NUMBER: _ClassVar[int]
    EVAL_EVERY_FIELD_NUMBER: _ClassVar[int]
    GRAD_CLIP_FIELD_NUMBER: _ClassVar[int]
    LEARNING_RATE_FIELD_NUMBER: _ClassVar[int]
    LR_SCHEDULE_FIELD_NUMBER: _ClassVar[int]
    MODEL_CONFIG_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_DIR_FIELD_NUMBER: _ClassVar[int]
    PRECISION_FIELD_NUMBER: _ClassVar[int]
    PROMPT_DROPOUT_FIELD_NUMBER: _ClassVar[int]
    RESUME_FROM_FIELD_NUMBER: _ClassVar[int]
    RUN_NAME_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_EVERY_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    STEPS_FIELD_NUMBER: _ClassVar[int]
    TEST_LOSS_EVERY_FIELD_NUMBER: _ClassVar[int]
    TEST_LOSS_SAMPLES_FIELD_NUMBER: _ClassVar[int]
    WARMUP_STEPS_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_DECAY_FIELD_NUMBER: _ClassVar[int]
    batch_size: int
    beta1: float
    beta2: float
    checkpoint_every: int
    data_dir: str
    device: str
    ema_decay: float
    eta_min: float
    eval_every: int
    grad_clip: float
    learning_rate: float
    lr_schedule: LRSchedule
    model_config: str
    output_dir: str
    precision: Precision
    prompt_dropout: float
    resume_from: str
    run_name: str
    sample_every: int
    seed: int
    steps: int
    test_loss_every: int
    test_loss_samples: int
    warmup_steps: int
    weight_decay: float
    def __init__(self, run_name: _Optional[str] = ..., output_dir: _Optional[str] = ..., data_dir: _Optional[str] = ..., model_config: _Optional[str] = ..., seed: _Optional[int] = ..., batch_size: _Optional[int] = ..., steps: _Optional[int] = ..., learning_rate: _Optional[float] = ..., beta1: _Optional[float] = ..., beta2: _Optional[float] = ..., weight_decay: _Optional[float] = ..., warmup_steps: _Optional[int] = ..., lr_schedule: _Optional[_Union[LRSchedule, str]] = ..., grad_clip: _Optional[float] = ..., precision: _Optional[_Union[Precision, str]] = ..., ema_decay: _Optional[float] = ..., checkpoint_every: _Optional[int] = ..., sample_every: _Optional[int] = ..., prompt_dropout: _Optional[float] = ..., device: _Optional[str] = ..., resume_from: _Optional[str] = ..., eta_min: _Optional[float] = ..., eval_every: _Optional[int] = ..., test_loss_every: _Optional[int] = ..., test_loss_samples: _Optional[int] = ...) -> None: ...

class WanVaeConfig(_message.Message):
    __slots__ = ["device", "dtype", "vae_checkpoint", "vae_module_path", "z_dim"]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    VAE_CHECKPOINT_FIELD_NUMBER: _ClassVar[int]
    VAE_MODULE_PATH_FIELD_NUMBER: _ClassVar[int]
    Z_DIM_FIELD_NUMBER: _ClassVar[int]
    device: str
    dtype: DType
    vae_checkpoint: str
    vae_module_path: str
    z_dim: int
    def __init__(self, vae_checkpoint: _Optional[str] = ..., vae_module_path: _Optional[str] = ..., z_dim: _Optional[int] = ..., device: _Optional[str] = ..., dtype: _Optional[_Union[DType, str]] = ...) -> None: ...

class DType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = []

class Precision(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = []

class LRSchedule(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = []
