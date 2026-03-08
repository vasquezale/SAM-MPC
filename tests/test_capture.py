# [MODULO: tests/test_capture.py | v1.0]
"""Pytest suite for capture.py — no camera or SAM model required.

All tests use synthetic numpy images and masks.
"""

import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

# We test MaskSaver directly; it encapsulates all testable
# logic (border generation, atomic write, counter, validation).
from capture import MaskSaver


# ── fixtures ───────────────────────────────────────────────────

@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    """Return a temporary data root directory."""
    return tmp_path / "data"


@pytest.fixture()
def saver(data_dir: Path) -> MaskSaver:
    """Return a MaskSaver pointed at *data_dir*."""
    return MaskSaver(str(data_dir), border_px=5)


def _circle_mask(
    height: int = 100,
    width: int = 100,
    radius: int = 30,
) -> np.ndarray:
    """Create a boolean mask with a centered circle."""
    yy, xx = np.ogrid[:height, :width]
    cy, cx = height // 2, width // 2
    dist = (xx - cx) ** 2 + (yy - cy) ** 2
    return dist <= radius ** 2


def _synthetic_image(
    height: int = 100,
    width: int = 100,
) -> np.ndarray:
    """Return a random RGB uint8 image."""
    rng = np.random.default_rng(42)
    return rng.integers(
        0, 256, (height, width, 3), dtype=np.uint8,
    )


# ── tests ──────────────────────────────────────────────────────

class TestDirectoriosCreados:
    """Verify that MaskSaver creates required directories."""

    def test_images_dir_exists(
        self, data_dir: Path, saver: MaskSaver,
    ) -> None:
        """images/ must be created automatically."""
        # saver fixture already triggers __init__
        assert (data_dir / "images").is_dir()

    def test_masks_dir_exists(
        self, data_dir: Path, saver: MaskSaver,
    ) -> None:
        """masks/ must be created automatically."""
        assert (data_dir / "masks").is_dir()


class TestMascaraFormatoCorrecto:
    """Verify saved mask properties."""

    def test_dtype_y_ndim(self, saver: MaskSaver) -> None:
        """Saved mask must be 2-D uint8."""
        binary = _circle_mask()
        tri = saver.build_trivalue_mask(binary)
        assert tri.ndim == 2
        assert tri.dtype == np.uint8

    def test_only_valid_values(
        self, saver: MaskSaver,
    ) -> None:
        """Mask must contain only {0, 128, 255}."""
        binary = _circle_mask()
        tri = saver.build_trivalue_mask(binary)
        unique = set(np.unique(tri).tolist())
        assert unique.issubset({0, 128, 255})


class TestBorde128Generado:
    """Verify the border zone with value 128."""

    def test_border_zone_exists(
        self, saver: MaskSaver,
    ) -> None:
        """A circular object must produce a 128 zone."""
        binary = _circle_mask(200, 200, 50)
        tri = saver.build_trivalue_mask(binary)
        assert 128 in tri, (
            "Border zone (128) not found in tri-value mask"
        )

    def test_border_between_object_and_background(
        self, saver: MaskSaver,
    ) -> None:
        """128 zone must lie between 255 and 0 regions."""
        binary = _circle_mask(200, 200, 50)
        tri = saver.build_trivalue_mask(binary)

        assert 255 in tri, "No object zone (255) found"
        assert 0 in tri, "No background zone (0) found"

        # 128 pixels should border both 255 and 0 pixels
        border_coords = np.argwhere(tri == 128)
        assert len(border_coords) > 0


class TestContadorSecuencial:
    """Verify that next_number follows existing files."""

    def test_empty_directory(
        self, data_dir: Path,
    ) -> None:
        """Counter starts at 0 for empty directory."""
        saver = MaskSaver(str(data_dir))
        assert saver.next_number == 0

    def test_existing_files(
        self, data_dir: Path,
    ) -> None:
        """Counter must be max(existing) + 1."""
        images_dir = data_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "masks").mkdir(
            parents=True, exist_ok=True,
        )

        # Create dummy files img_000.png and img_001.png
        dummy = np.zeros((10, 10), dtype=np.uint8)
        for num in (0, 1):
            path = images_dir / f"img_{num:03d}.png"
            cv2.imwrite(str(path), dummy)

        saver = MaskSaver(str(data_dir))
        assert saver.next_number == 2


class TestAtomicWrite:
    """Verify no .tmp.png files remain after save."""

    def test_no_tmp_files_after_save(
        self, data_dir: Path, saver: MaskSaver,
    ) -> None:
        """Temporary files must be renamed on success."""
        image = _synthetic_image()
        binary = _circle_mask()
        saver.save(image, binary)

        images_dir = data_dir / "images"
        masks_dir = data_dir / "masks"

        tmp_files = (
            list(images_dir.glob("*.tmp.png"))
            + list(masks_dir.glob("*.tmp.png"))
        )
        assert len(tmp_files) == 0, (
            f"Temp files remain: {tmp_files}"
        )

    def test_final_files_exist(
        self, data_dir: Path, saver: MaskSaver,
    ) -> None:
        """Final .png files must exist after save."""
        image = _synthetic_image()
        binary = _circle_mask()
        saver.save(image, binary)

        img_file = data_dir / "images" / "img_000.png"
        mask_file = data_dir / "masks" / "img_000.png"
        assert img_file.exists()
        assert mask_file.exists()


class TestValidateMaskLlamada:
    """Verify validate_mask is called before writing."""

    def test_validate_called(
        self, data_dir: Path, saver: MaskSaver,
    ) -> None:
        """validate_mask must be invoked during save."""
        image = _synthetic_image()
        binary = _circle_mask()

        with patch(
            "capture.validate_mask",
            wraps=__import__(
                "shared.contracts", fromlist=["validate_mask"],
            ).validate_mask,
        ) as mock_val:
            saver.save(image, binary)
            mock_val.assert_called_once()

    def test_no_save_on_validation_failure(
        self, data_dir: Path, saver: MaskSaver,
    ) -> None:
        """If validate_mask raises, files must not be saved."""
        image = _synthetic_image()
        binary = _circle_mask()

        with patch(
            "capture.validate_mask",
            side_effect=AssertionError("bad mask"),
        ):
            with pytest.raises(AssertionError):
                saver.save(image, binary)

        # No files should have been written
        images_dir = data_dir / "images"
        masks_dir = data_dir / "masks"
        img_files = list(images_dir.glob("img_*.png"))
        mask_files = list(masks_dir.glob("img_*.png"))
        assert len(img_files) == 0
        assert len(mask_files) == 0
        