# [MODULO: modules/train/feature_extractor.py | v1.0]
"""Vectorized feature extraction from images and masks.

Extracts the five-dimensional feature vector
z = [R, G, B, x, y]^T  normalised to [0, 1] for every pixel,
split into object (mask == 255) and background (mask == 0).
Pixels with mask == 128 (border) are excluded entirely.
"""

from typing import List, Tuple

import numpy as np

from shared.contracts import validate_image, validate_mask


def _build_coordinate_grids(
    height: int,
    width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build normalised spatial coordinate grids.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        x_grid: Array of shape (height, width) with column
            indices normalised to [0, 1].
        y_grid: Array of shape (height, width) with row
            indices normalised to [0, 1].
    """
    denom_x = max(width - 1, 1)
    denom_y = max(height - 1, 1)
    cols = np.arange(width, dtype=np.float64) / denom_x
    rows = np.arange(height, dtype=np.float64) / denom_y
    x_grid, y_grid = np.meshgrid(cols, rows)
    return x_grid, y_grid


def extract_features(
    images: List[np.ndarray],
    masks: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract normalised feature vectors from image-mask pairs.

    For each image-mask pair the function:
      1. Validates both arrays via shared contracts.
      2. Builds z = [R, G, B, x, y] normalised to [0, 1].
      3. Splits pixels into *object* (mask == 255) and
         *background* (mask == 0), discarding border (128).

    The implementation is fully vectorised — zero ``for`` loops
    over pixels.

    Args:
        images: List of RGB uint8 arrays, each (H, W, 3).
        masks: List of single-channel uint8 masks with values
            in {0, 128, 255}.  Must match *images* in length
            and spatial dimensions.

    Returns:
        pixels_obj: float64 array of shape (N_obj, 5).
        pixels_bg:  float64 array of shape (N_bg, 5).

    Raises:
        AssertionError: If any contract check fails.
        ValueError: If images and masks lengths differ or
            spatial dimensions do not match.
    """
    if len(images) != len(masks):
        raise ValueError(
            f"images ({len(images)}) and masks "
            f"({len(masks)}) must have same length"
        )

    obj_parts: List[np.ndarray] = []
    bg_parts: List[np.ndarray] = []

    for img, mask in zip(images, masks):
        validate_image(img)
        validate_mask(mask)

        h_img, w_img = img.shape[:2]
        h_msk, w_msk = mask.shape[:2]
        if (h_img, w_img) != (h_msk, w_msk):
            raise ValueError(
                f"Image shape ({h_img}, {w_img}) != "
                f"mask shape ({h_msk}, {w_msk})"
            )

        x_grid, y_grid = _build_coordinate_grids(
            h_img, w_img
        )

        # z = [R, G, B, x, y] normalised — shape (H*W, 5)
        rgb = img.reshape(-1, 3).astype(np.float64) / 255.0
        x_flat = x_grid.ravel()
        y_flat = y_grid.ravel()
        features = np.column_stack(
            (rgb, x_flat, y_flat)
        )

        mask_flat = mask.ravel()
        obj_idx = mask_flat == 255
        bg_idx = mask_flat == 0

        if np.any(obj_idx):
            obj_parts.append(features[obj_idx])
        if np.any(bg_idx):
            bg_parts.append(features[bg_idx])

    pixels_obj = (
        np.concatenate(obj_parts, axis=0)
        if obj_parts
        else np.empty((0, 5), dtype=np.float64)
    )
    pixels_bg = (
        np.concatenate(bg_parts, axis=0)
        if bg_parts
        else np.empty((0, 5), dtype=np.float64)
    )

    return pixels_obj, pixels_bg


def balance_classes(
    pixels_obj: np.ndarray,
    pixels_bg: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Downsample the larger class to match the smaller.

    Uses a fixed random seed for reproducibility.

    Args:
        pixels_obj: Object features of shape (N_obj, D).
        pixels_bg: Background features of shape (N_bg, D).
        seed: Random seed for the sampler.

    Returns:
        Balanced tuple (pixels_obj, pixels_bg) where both
        arrays have the same number of rows.
    """
    n_obj = pixels_obj.shape[0]
    n_bg = pixels_bg.shape[0]
    n_min = min(n_obj, n_bg)

    if n_min == 0:
        return pixels_obj, pixels_bg

    rng = np.random.default_rng(seed)

    if n_obj > n_min:
        idx = rng.choice(n_obj, n_min, replace=False)
        pixels_obj = pixels_obj[idx]
    if n_bg > n_min:
        idx = rng.choice(n_bg, n_min, replace=False)
        pixels_bg = pixels_bg[idx]

    return pixels_obj, pixels_bg
