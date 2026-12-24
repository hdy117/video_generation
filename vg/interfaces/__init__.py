"""Interfaces (Protocol only): trainer collaborators that tests can replace."""

from vg.interfaces.checkpoint import CheckpointStore
from vg.interfaces.logger import MetricsLogger
from vg.interfaces.sampler import Sampler

__all__ = ["CheckpointStore", "MetricsLogger", "Sampler"]
