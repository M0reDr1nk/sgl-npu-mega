"""Inference-stack adapters."""

from .base import Stack
from .sglang import SGLangStack

__all__ = ["Stack", "SGLangStack"]
