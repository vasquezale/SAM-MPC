# [MODULO: shared/__init__.py | v1.2]
"""Shared utilities for the segmentation pipeline."""

from shared.projection import build_projection_matrix
from shared.contracts import (
    validate_mask,
    validate_image,
    validate_model,
)
from shared.gradient_check import gradient_check

__all__ = [
    "build_projection_matrix",
    "validate_mask",
    "validate_image",
    "validate_model",
    "gradient_check",
]
