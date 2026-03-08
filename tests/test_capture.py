# [MODULO: tests/test_capture.py | v2.0]
"""Pytest suite for the capture module.

No real camera or SAM model required — all external
dependencies are mocked.
"""

import os
from pathlib import Path
from unittest.mock import (
    MagicMock, patch, PropertyMock,
)

import cv2
import numpy as np
import pytest

# ── import under test (no Qt / SAM needed) ─────────────
from modules.capture.mask_saver import MaskSaver


# ═══════════════════════════════════════════════════════════
#  FIXTURES
# ═══════════════════════════════════════════════════════════

@pytest.fixture()
def tmp_data(tmp_path):
    """Provide a temporary data directory."""
    return str(tmp_path / "data")


@pytest.fixture()
def saver(tmp_data):
    """MaskSaver with default border."""
    return MaskSaver(tmp_data, border_px=5)


@pytest.fixture()
def synthetic_mask():
    """100x100 boolean circular mask."""
    mask = np.zeros((100, 100), dtype=bool)
    yy, xx = np.ogrid[:100, :100]
    circle = ((xx - 50) ** 2 + (yy - 50) ** 2) <= 900
    mask[circle] = True
    return mask


@pytest.fixture()
def synthetic_image():
    """100x100 RGB uint8 image."""
    rng = np.random.default_rng(42)
    return rng.integers(
        0, 256, (100, 100, 3), dtype=np.uint8,
    )


# ═══════════════════════════════════════════════════════════
#  MaskSaver — directory creation
# ═══════════════════════════════════════════════════════════

def test_directorios_creados(tmp_data):
    """MaskSaver creates images/ and masks/ dirs."""
    MaskSaver(tmp_data, border_px=5)
    assert os.path.isdir(
        os.path.join(tmp_data, "images"),
    )
    assert os.path.isdir(
        os.path.join(tmp_data, "masks"),
    )


# ═══════════════════════════════════════════════════════════
#  MaskSaver — mask format
# ═══════════════════════════════════════════════════════════

def test_mascara_formato_correcto(
    saver, synthetic_image, synthetic_mask,
):
    """Saved mask is 2-D uint8 with values in {0, 128, 255}."""
    import cv2  # pylint: disable=import-outside-toplevel

    saver.save(synthetic_image, synthetic_mask)

    mask_path = (
        Path(saver._data_dir)
        / "masks" / "img_000.png"
    )
    loaded = cv2.imread(
        str(mask_path), cv2.IMREAD_GRAYSCALE,
    )
    assert loaded is not None
    assert loaded.ndim == 2
    assert loaded.dtype == np.uint8
    unique = set(np.unique(loaded).tolist())
    assert unique.issubset({0, 128, 255})


# ═══════════════════════════════════════════════════════════
#  MaskSaver — border 128 generation
# ═══════════════════════════════════════════════════════════

def test_borde_128_generado(saver, synthetic_mask):
    """Circular object produces border zone (value 128)."""
    tri = saver.build_trivalue_mask(synthetic_mask)
    assert 128 in tri, (
        "Border value 128 not found in tri-value mask"
    )
    assert 0 in tri
    assert 255 in tri


# ═══════════════════════════════════════════════════════════
#  MaskSaver — sequential counter
# ═══════════════════════════════════════════════════════════

def test_contador_secuencial(
    tmp_data, synthetic_image, synthetic_mask,
):
    """With img_000 and img_001 existing, next is 2."""
    saver = MaskSaver(tmp_data, border_px=5)
    saver.save(synthetic_image, synthetic_mask)
    saver.save(synthetic_image, synthetic_mask)

    saver2 = MaskSaver(tmp_data, border_px=5)
    assert saver2.next_number == 2


# ═══════════════════════════════════════════════════════════
#  MaskSaver — atomic write
# ═══════════════════════════════════════════════════════════

def test_atomic_write(
    saver, synthetic_image, synthetic_mask,
):
    """No .tmp.png files remain after successful save."""
    saver.save(synthetic_image, synthetic_mask)

    img_dir = Path(saver._data_dir) / "images"
    mask_dir = Path(saver._data_dir) / "masks"

    tmp_files = (
        list(img_dir.glob("*.tmp.png"))
        + list(mask_dir.glob("*.tmp.png"))
    )
    assert len(tmp_files) == 0, (
        f"Leftover tmp files: {tmp_files}"
    )


# ═══════════════════════════════════════════════════════════
#  MaskSaver — validate_mask called
# ═══════════════════════════════════════════════════════════

def test_validate_mask_llamada(
    saver, synthetic_image,
):
    """If validate_mask raises, no files are saved."""
    bad_mask = np.ones((100, 100), dtype=bool)

    with patch(
        "modules.capture.mask_saver.validate_mask",
        side_effect=AssertionError("bad mask"),
    ):
        with pytest.raises(AssertionError):
            saver.save(synthetic_image, bad_mask)

    img_dir = Path(saver._data_dir) / "images"
    mask_dir = Path(saver._data_dir) / "masks"

    saved = (
        list(img_dir.glob("img_*.png"))
        + list(mask_dir.glob("img_*.png"))
    )
    assert len(saved) == 0, (
        "Files saved despite validation failure"
    )


# ═══════════════════════════════════════════════════════════
#  SAMService — arch detection
# ═══════════════════════════════════════════════════════════

def test_sam_service_deteccion_vit_h():
    """File 'sam_vit_h_4b8939.pth' -> mtype == 'vit_h'."""
    with patch(
        "modules.capture.sam_service.sam_model_registry",
    ) as mock_reg, patch(
        "modules.capture.sam_service.SamPredictor",
    ):
        mock_sam = MagicMock()
        mock_reg.__getitem__ = MagicMock(
            return_value=MagicMock(return_value=mock_sam),
        )
        from modules.capture.sam_service import (
            SAMService,
        )
        svc = SAMService(
            "sam_vit_h_4b8939.pth", device="cpu",
        )
        assert svc.model_type == "vit_h"


def test_sam_service_deteccion_vit_b():
    """File 'sam_vit_b_01ec64.pth' -> mtype == 'vit_b'."""
    with patch(
        "modules.capture.sam_service.sam_model_registry",
    ) as mock_reg, patch(
        "modules.capture.sam_service.SamPredictor",
    ):
        mock_sam = MagicMock()
        mock_reg.__getitem__ = MagicMock(
            return_value=MagicMock(return_value=mock_sam),
        )
        from modules.capture.sam_service import (
            SAMService,
        )
        svc = SAMService(
            "sam_vit_b_01ec64.pth", device="cpu",
        )
        assert svc.model_type == "vit_b"


# ═══════════════════════════════════════════════════════════
#  CameraService — start / stop with mock
# ═══════════════════════════════════════════════════════════

def test_camera_service_inicio():
    """cam.start() -> cam.is_active == True."""
    with patch(
        "modules.capture.camera_service.cv2"
    ) as mock_cv2, patch(
        "modules.capture.camera_service.QTimer",
    ):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cv2.VideoCapture.return_value = mock_cap

        from modules.capture.camera_service import (
            CameraService,
        )
        cam = CameraService.__new__(CameraService)
        cam._camera_index = 0
        cam._cap = None
        cam._is_running = False
        cam._timer = MagicMock()

        cam.start()
        assert cam.is_active is True


def test_camera_service_parada():
    """cam.stop() -> cam.is_active == False."""
    from modules.capture.camera_service import (
        CameraService,
    )
    cam = CameraService.__new__(CameraService)
    cam._cap = MagicMock()
    cam._is_running = True
    cam._timer = MagicMock()

    mock_cap = cam._cap
    cam.stop()
    assert cam.is_active is False
    mock_cap.release.assert_called_once()


# ═══════════════════════════════════════════════════════════
#  SAMWorker — emits mask_ready
# ═══════════════════════════════════════════════════════════

def test_sam_worker_emite_mask_ready():
    """SAMWorker emits mask_ready with mock service."""
    fake_mask = np.ones((50, 50), dtype=bool)
    fake_score = 0.95

    mock_service = MagicMock()
    mock_service.predict.return_value = (
        fake_mask, fake_score,
    )

    from modules.capture.sam_service import SAMWorker

    worker = SAMWorker(
        service=mock_service,
        image=np.zeros((50, 50, 3), dtype=np.uint8),
        points=[(25, 25)],
        labels=[1],
    )

    received = []

    def on_ready(mask, score):
        received.append((mask, score))

    worker.mask_ready.connect(on_ready)
    worker.run()

    assert len(received) == 1
    np.testing.assert_array_equal(
        received[0][0], fake_mask,
    )
    assert received[0][1] == pytest.approx(0.95)
