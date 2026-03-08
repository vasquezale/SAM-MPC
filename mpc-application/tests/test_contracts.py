# [MODULO: test_contracts.py | FUNCIÓN: suite | v1.0]
"""Pytest suite for shared/contracts.py — mask, image, model."""

import numpy as np
import pytest

from shared.contracts import (
    validate_mask,
    validate_image,
    validate_model,
)

# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def valid_mask() -> np.ndarray:
    """100x100 mask with all three valid values."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:40, 10:40] = 255
    mask[38:42, 10:40] = 128
    return mask


@pytest.fixture()
def valid_image() -> np.ndarray:
    """100x100 RGB image."""
    rng = np.random.default_rng(42)
    return rng.integers(
        0, 256, size=(100, 100, 3), dtype=np.uint8
    )


@pytest.fixture()
def valid_gmm_model() -> dict:
    """Minimal valid GMM model dict (K=4, D=3)."""
    rng = np.random.default_rng(42)
    k_comp, dim = 4, 3

    def _gmm_group():
        return {
            "alpha": rng.standard_normal(k_comp),
            "mu": rng.standard_normal((k_comp, dim)),
            "L": rng.standard_normal((k_comp, dim, dim)),
        }

    return {
        "model_type": "gmm",
        "version": "1.0",
        "A": rng.standard_normal((3, 5)),
        "gmm_objeto": _gmm_group(),
        "gmm_fondo": _gmm_group(),
    }


@pytest.fixture()
def valid_histogram_model() -> dict:
    """Minimal valid histogram model dict."""
    rng = np.random.default_rng(42)

    def _hist_group():
        return {
            "hist_R": rng.random(32),
            "hist_G": rng.random(32),
            "hist_B": rng.random(32),
            "hist_x": rng.random(3),
            "hist_y": rng.random(3),
            "edges_RGB": np.linspace(0, 1, 33),
            "edges_xy": np.linspace(0, 1, 4),
        }

    return {
        "model_type": "histogram",
        "version": "1.0",
        "A": rng.standard_normal((3, 5)),
        "histogram_objeto": _hist_group(),
        "histogram_fondo": _hist_group(),
    }


# ── validate_mask ────────────────────────────────────────────────────────────


def test_validate_mask_correcta(valid_mask) -> None:
    """Valid mask passes without exception."""
    validate_mask(valid_mask)


def test_validate_mask_falla_bgr() -> None:
    """3-D array (H, W, 3) must raise AssertionError."""
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(AssertionError, match="2-D"):
        validate_mask(bgr)


def test_validate_mask_falla_valores_invalidos() -> None:
    """Values outside {0, 128, 255} must raise."""
    mask = np.full((50, 50), 42, dtype=np.uint8)
    with pytest.raises(AssertionError, match="invalid"):
        validate_mask(mask)


def test_validate_mask_falla_dtype() -> None:
    """float32 dtype must raise AssertionError."""
    mask = np.zeros((50, 50), dtype=np.float32)
    with pytest.raises(AssertionError, match="uint8"):
        validate_mask(mask)


# ── validate_image ───────────────────────────────────────────────────────────


def test_validate_image_correcta(valid_image) -> None:
    """Valid RGB image passes without exception."""
    validate_image(valid_image)


def test_validate_image_falla_canal_unico() -> None:
    """2-D grayscale array must raise AssertionError."""
    gray = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(AssertionError, match="3-D"):
        validate_image(gray)


def test_validate_image_falla_4_canales() -> None:
    """4-channel RGBA must raise AssertionError."""
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    with pytest.raises(AssertionError, match="3 channels"):
        validate_image(rgba)


def test_validate_image_falla_dtype() -> None:
    """float64 dtype must raise AssertionError."""
    img = np.zeros((100, 100, 3), dtype=np.float64)
    with pytest.raises(AssertionError, match="uint8"):
        validate_image(img)


# ── validate_model — GMM ─────────────────────────────────────────────────────


def test_validate_model_gmm_correcto(
    valid_gmm_model,
) -> None:
    """Valid GMM model passes without exception."""
    validate_model(valid_gmm_model)


def test_validate_model_falla_tipo_invalido() -> None:
    """Unknown model_type must raise AssertionError."""
    model = {
        "model_type": "svm",
        "version": "1.0",
        "A": np.zeros((3, 5)),
    }
    with pytest.raises(AssertionError, match="model_type"):
        validate_model(model)


def test_validate_model_falla_A_shape() -> None:
    """A with wrong shape must raise AssertionError."""
    model = {
        "model_type": "gmm",
        "version": "1.0",
        "A": np.zeros((5, 3)),
        "gmm_objeto": {
            "alpha": np.zeros(4),
            "mu": np.zeros((4, 3)),
            "L": np.zeros((4, 3, 3)),
        },
        "gmm_fondo": {
            "alpha": np.zeros(4),
            "mu": np.zeros((4, 3)),
            "L": np.zeros((4, 3, 3)),
        },
    }
    with pytest.raises(AssertionError, match=r"\(3, 5\)"):
        validate_model(model)


def test_validate_model_falla_sin_version() -> None:
    """Missing version key must raise AssertionError."""
    model = {
        "model_type": "gmm",
        "A": np.zeros((3, 5)),
    }
    with pytest.raises(AssertionError, match="version"):
        validate_model(model)


def test_validate_model_gmm_falla_mu_shape() -> None:
    """Inconsistent K between alpha and mu must raise."""
    model = {
        "model_type": "gmm",
        "version": "1.0",
        "A": np.zeros((3, 5)),
        "gmm_objeto": {
            "alpha": np.zeros(4),
            "mu": np.zeros((2, 3)),
            "L": np.zeros((4, 3, 3)),
        },
        "gmm_fondo": {
            "alpha": np.zeros(4),
            "mu": np.zeros((4, 3)),
            "L": np.zeros((4, 3, 3)),
        },
    }
    with pytest.raises(AssertionError, match="K mismatch"):
        validate_model(model)


# ── validate_model — histogram ───────────────────────────────────────────────


def test_validate_model_histogram_correcto(
    valid_histogram_model,
) -> None:
    """Valid histogram model passes without exception."""
    validate_model(valid_histogram_model)


def test_validate_model_histogram_falla_shape() -> None:
    """hist_R with wrong bin count must raise."""
    rng = np.random.default_rng(0)

    def _hist_group():
        return {
            "hist_R": rng.random(32),
            "hist_G": rng.random(32),
            "hist_B": rng.random(32),
            "hist_x": rng.random(3),
            "hist_y": rng.random(3),
            "edges_RGB": np.linspace(0, 1, 33),
            "edges_xy": np.linspace(0, 1, 4),
        }

    bad_grupo = _hist_group()
    bad_grupo["hist_R"] = rng.random(16)

    model = {
        "model_type": "histogram",
        "version": "1.0",
        "A": rng.standard_normal((3, 5)),
        "histogram_objeto": bad_grupo,
        "histogram_fondo": _hist_group(),
    }
    with pytest.raises(AssertionError, match="hist_R"):
        validate_model(model)
