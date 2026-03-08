# [MODULO: shared/__init__.py | v1.1]
"""Shared utilities for the segmentation pipeline."""

from shared.projection import build_projection_matrix
from shared.contracts import (
    validate_mask,
    validate_image,
    validate_model,
)

__all__ = [
    "build_projection_matrix",
    "validate_mask",
    "validate_image",
    "validate_model",
]