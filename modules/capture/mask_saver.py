# [MODULO: modules/capture/mask_saver.py | v2.0]
"""Mask post-processing, validation, and atomic persistence.

Generates the tri-value mask (0 / 128 / 255) via morphological
dilation and erosion, validates with ``shared.contracts``, and
saves both image and mask using atomic write (tmp + rename).
"""

import os
from pathlib import Path

import numpy as np
import cv2

from shared.contracts import validate_mask


class MaskSaver:
    """Save image + tri-value mask pairs to disk.

    Responsibilities:
        - Create ``{data_dir}/images/`` and
          ``{data_dir}/masks/`` if missing.
        - Generate border zone (value 128) via
          morphological dilation / erosion.
        - Validate mask with ``validate_mask()``.
        - Atomic write: ``.tmp.png`` then rename.
        - Sequential counter: ``max(existing) + 1``.

    Args:
        data_dir: Root data directory.
        border_px: Kernel size for morphological ops.
    """

    _PREFIX = "img"

    def __init__(
        self, data_dir: str, border_px: int = 5,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._images_dir = self._data_dir / "images"
        self._masks_dir = self._data_dir / "masks"
        self._border_px = border_px

        self._images_dir.mkdir(
            parents=True, exist_ok=True,
        )
        self._masks_dir.mkdir(
            parents=True, exist_ok=True,
        )

        self._next_num = self._scan_next_number()

    # ── sequential counter ─────────────────────────────────

    def _scan_next_number(self) -> int:
        """Find max existing index + 1, or 0."""
        existing: list[int] = []
        for fname in os.listdir(self._images_dir):
            if not (
                fname.startswith(self._PREFIX)
                and fname.endswith(".png")
            ):
                continue
            try:
                stem = os.path.splitext(fname)[0]
                num = int(stem.split("_")[1])
                existing.append(num)
            except (IndexError, ValueError):
                continue
        return max(existing) + 1 if existing else 0

    @property
    def next_number(self) -> int:
        """The next sequential file number."""
        return self._next_num

    # ── border generation ──────────────────────────────────

    def build_trivalue_mask(
        self, binary_mask: np.ndarray,
    ) -> np.ndarray:
        """Convert boolean mask to tri-value uint8.

        Args:
            binary_mask: Boolean (H, W) from SAM.

        Returns:
            uint8 array with values in {0, 128, 255}.
        """
        mask_u8 = binary_mask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self._border_px, self._border_px),
        )
        dilated = cv2.dilate(mask_u8, kernel)
        eroded = cv2.erode(mask_u8, kernel)
        border_zone = dilated - eroded

        result = np.zeros_like(mask_u8)
        result[eroded == 255] = 255
        result[border_zone == 255] = 128
        return result

    # ── save ───────────────────────────────────────────────

    def save(
        self,
        image_rgb: np.ndarray,
        binary_mask: np.ndarray,
    ) -> int:
        """Save image and tri-value mask atomically.

        Args:
            image_rgb: RGB uint8 array (H, W, 3).
            binary_mask: Boolean mask (H, W) from SAM.

        Returns:
            The sequential number used for this pair.

        Raises:
            AssertionError: If ``validate_mask`` fails.
        """
        tri_mask = self.build_trivalue_mask(binary_mask)
        validate_mask(tri_mask)

        base = f"{self._PREFIX}_{self._next_num:03d}"

        img_path = self._images_dir / f"{base}.png"
        mask_path = self._masks_dir / f"{base}.png"

        img_bgr = cv2.cvtColor(
            image_rgb, cv2.COLOR_RGB2BGR,
        )

        img_tmp = img_path.with_suffix(".tmp.png")
        mask_tmp = mask_path.with_suffix(".tmp.png")

        cv2.imwrite(str(img_tmp), img_bgr)
        cv2.imwrite(str(mask_tmp), tri_mask)

        img_tmp.rename(img_path)
        mask_tmp.rename(mask_path)

        saved_num = self._next_num
        self._next_num += 1
        return saved_num
    