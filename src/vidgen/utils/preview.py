"""Render dataset previews and duration histograms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


class DataPreviewWriter:
    """Save human-readable previews of preprocessed clips."""

    def save_clip_grid(
        self,
        path: Path,
        *,
        clips: np.ndarray,
        labels: Sequence[int],
        class_names: Sequence[str],
        target_fps: float,
    ) -> None:
        """Save a [N, T, H, W, 3] uint8 tensor as an N x 10 frame grid."""
        if len(clips) == 0:
            return
        num_frames = min(10, clips.shape[1])
        frame_indices = np.linspace(
            0, clips.shape[1] - 1, num_frames
        ).round().astype(int)

        fig, axes = plt.subplots(
            len(clips),
            num_frames,
            figsize=(num_frames * 1.15, len(clips) * 1.35),
            squeeze=False,
        )
        fig.suptitle("Preprocessed clips", fontsize=12)
        for row in range(len(clips)):
            name = class_names[int(labels[row])]
            axes[row, 0].set_ylabel(name, fontsize=8)
            for col, frame_index in enumerate(frame_indices):
                axis = axes[row, col]
                axis.imshow(clips[row, frame_index])
                axis.set_xticks([])
                axis.set_yticks([])
                if row == 0:
                    axis.set_title(
                        f"t={frame_index / target_fps:.1f}s", fontsize=8
                    )
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)

    def save_duration_histogram(
        self, path: Path, durations: Mapping[str, Sequence[float]]
    ) -> None:
        """Save one duration histogram per split."""
        if not durations:
            return
        fig, axes = plt.subplots(
            1, len(durations), figsize=(4.2 * len(durations), 3.2), squeeze=False
        )
        for axis, (split, values) in zip(axes[0], durations.items(), strict=True):
            axis.hist(np.asarray(values, dtype=np.float64), bins=20, color="#4C72B0")
            axis.set_title(f"{split} durations")
            axis.set_xlabel("duration (s)")
            axis.set_ylabel("clips")
            axis.grid(alpha=0.25)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
