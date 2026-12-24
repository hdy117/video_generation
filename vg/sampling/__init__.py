"""Sampling: Euler ODE + classifier-free guidance."""

from vg.sampling.cfg import apply_cfg
from vg.sampling.euler import EulerSampler

__all__ = ["EulerSampler", "apply_cfg"]
