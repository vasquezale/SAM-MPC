# [MODULO: tests/test_view.py | FUNCIÓN: suite | v1.0]
"""TDD test suite for the view module.

Covers: model loading, dimension parsing, GMM viewer,
Histogram viewer, and CLI options.
"""

import os
import tempfile

import numpy as np
import pytest

from modules.view.data.model_loader import (
    load_model,
    parse_dims,
    DIMENSION_MAP,
)
from modules.view.models import GMMViewer, HistogramViewer


# ── helpers ──────────────────────────────────────────────────


def _create_gmm_model(tmp_dir: str, k: int = 2, dim: int = 5) -> str:
    """Create a temporary GMM model file."""
    path = os.path.join(tmp_dir, "gmm_model.npz")

    mu = np.random.rand(k, dim).astype(np.float64) * 0.5 + 0.25
    L = np.zeros((k, dim, dim), dtype=np.float64)
    for i in range(k):
        L[i] = np.eye(dim) * 0.1
    alpha = np.random.rand(k).astype(np.float64)
    alpha = alpha / alpha.sum()

    A = np.eye(3, 5)

    np.savez(
        path,
        model_type="gmm",
        version="1.0",
        A=A,
        mu_obj=mu,
        L_obj=L,
        alpha_obj=alpha,
        mu_bg=mu * 0.5,
        L_bg=L,
        alpha_bg=alpha,
    )
    return path


def _create_histogram_model(tmp_dir: str) -> str:
    """Create a temporary Histogram model file."""
    path = os.path.join(tmp_dir, "hist_model.npz")

    np.savez(
        path,
        model_type="histogram",
        version="1.0",
        A=np.eye(3, 5),
        hist_R_obj=np.random.rand(32).astype(np.float64),
        hist_G_obj=np.random.rand(32).astype(np.float64),
        hist_B_obj=np.random.rand(32).astype(np.float64),
        hist_x_obj=np.random.rand(3).astype(np.float64),
        hist_y_obj=np.random.rand(3).astype(np.float64),
        edges_RGB_obj=np.linspace(0, 1, 33).astype(np.float64),
        edges_xy_obj=np.linspace(0, 1, 4).astype(np.float64),
        hist_R_bg=np.random.rand(32).astype(np.float64),
        hist_G_bg=np.random.rand(32).astype(np.float64),
        hist_B_bg=np.random.rand(32).astype(np.float64),
        hist_x_bg=np.random.rand(3).astype(np.float64),
        hist_y_bg=np.random.rand(3).astype(np.float64),
        edges_RGB_bg=np.linspace(0, 1, 33).astype(np.float64),
        edges_xy_bg=np.linspace(0, 1, 4).astype(np.float64),
    )
    return path


# ── model_loader ──────────────────────────────────────────────


class TestModelLoader:
    """Tests for model loading."""

    def test_load_gmm_model(self) -> None:
        """GMM model loads correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _create_gmm_model(tmp)
            model_type, obj, bg = load_model(path)

            assert model_type == "gmm"
            assert "mu" in obj
            assert "L" in obj
            assert "alpha" in obj

    def test_load_histogram_model(self) -> None:
        """Histogram model loads correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _create_histogram_model(tmp)
            model_type, obj, bg = load_model(path)

            assert model_type == "histogram"
            assert "hist_R" in obj

    def test_load_invalid_path(self) -> None:
        """Invalid path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_model("/nonexistent/path/model.npz")

    def test_dimension_map(self) -> None:
        """Dimension map has correct values."""
        assert DIMENSION_MAP["R"] == 0
        assert DIMENSION_MAP["G"] == 1
        assert DIMENSION_MAP["B"] == 2
        assert DIMENSION_MAP["x"] == 3
        assert DIMENSION_MAP["y"] == 4


# ── dimension parsing ─────────────────────────────────────────


class TestDimensionParsing:
    """Tests for dimension parsing."""

    def test_parse_single_dim(self) -> None:
        """Single dimension parses correctly."""
        assert parse_dims(["R"]) == [0]
        assert parse_dims(["G"]) == [1]

    def test_parse_two_dims(self) -> None:
        """Two dimensions parse correctly."""
        assert parse_dims(["R", "G"]) == [0, 1]
        assert parse_dims(["x", "y"]) == [3, 4]

    def test_parse_three_dims(self) -> None:
        """Three dimensions parse correctly."""
        assert parse_dims(["R", "G", "B"]) == [0, 1, 2]
        assert parse_dims(["R", "x", "y"]) == [0, 3, 4]

    def test_parse_case_insensitive(self) -> None:
        """Dimension parsing is case insensitive."""
        assert parse_dims(["r", "g"]) == [0, 1]
        assert parse_dims(["X", "Y"]) == [3, 4]

    def test_parse_invalid_dim(self) -> None:
        """Invalid dimension raises ValueError."""
        with pytest.raises(ValueError):
            parse_dims(["Z"])
        with pytest.raises(ValueError):
            parse_dims(["invalid"])


# ── GMM viewer ──────────────────────────────────────────────


class TestGMMViewer:
    """Tests for GMM viewer."""

    def test_gmm_viewer_init(self) -> None:
        """GMMViewer initializes correctly."""
        params = {
            "mu": np.array([[0.2, 0.3], [0.6, 0.7]]),
            "L": np.array(
                [
                    [[0.1, 0], [0, 0.1]],
                    [[0.2, 0], [0, 0.2]],
                ]
            ),
            "alpha": np.array([0.3, 0.7]),
        }
        viewer = GMMViewer(params)

        assert viewer.k_components == 2
        assert viewer.mu.shape == (2, 2)

    def test_gmm_weights(self) -> None:
        """GMMViewer computes softmax weights."""
        params = {
            "mu": np.array([[0.2, 0.3], [0.6, 0.7]]),
            "L": np.array(
                [
                    [[0.1, 0], [0, 0.1]],
                    [[0.2, 0], [0, 0.2]],
                ]
            ),
            "alpha": np.array([1.0, 2.0]),
        }
        viewer = GMMViewer(params)

        assert viewer.weights.sum() == pytest.approx(1.0)
        assert np.all(viewer.weights > 0)

    def test_gmm_plot_2d(self) -> None:
        """GMMViewer plots 2D marginal."""
        import matplotlib.pyplot as plt

        params = {
            "mu": np.array([[0.2, 0.3], [0.6, 0.7]]),
            "L": np.array(
                [
                    [[0.1, 0], [0, 0.1]],
                    [[0.2, 0], [0, 0.2]],
                ]
            ),
            "alpha": np.array([0.5, 0.5]),
        }
        viewer = GMMViewer(params)

        fig = viewer.plot_marginal((0, 1))
        assert fig is not None
        plt.close(fig)

    def test_gmm_plot_3d(self) -> None:
        """GMMViewer plots 3D marginal."""
        import matplotlib.pyplot as plt

        params = {
            "mu": np.array([[0.2, 0.3, 0.4]]),
            "L": np.array(
                [
                    [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                ]
            ),
            "alpha": np.array([1.0]),
        }
        viewer = GMMViewer(params)

        fig = viewer.plot_marginal((0, 1, 2))
        assert fig is not None
        plt.close(fig)

    def test_gmm_model_info(self) -> None:
        """GMMViewer returns correct model info."""
        params = {
            "mu": np.array([[0.2, 0.3]]),
            "L": np.array([[[0.1, 0], [0, 0.1]]]),
            "alpha": np.array([1.0]),
        }
        viewer = GMMViewer(params)
        info = viewer.get_model_info()

        assert info["type"] == "gmm"
        assert info["k_components"] == 1


# ── histogram viewer ─────────────────────────────────────────


class TestHistogramViewer:
    """Tests for Histogram viewer."""

    def test_histogram_viewer_init(self) -> None:
        """HistogramViewer initializes correctly."""
        params = {
            "hist_R": np.random.rand(32),
            "hist_G": np.random.rand(32),
            "hist_B": np.random.rand(32),
            "hist_x": np.random.rand(3),
            "hist_y": np.random.rand(3),
            "edges_RGB": np.linspace(0, 1, 33),
            "edges_xy": np.linspace(0, 1, 4),
        }
        viewer = HistogramViewer(params)

        assert "R" in viewer.histograms

    def test_histogram_plot_2d(self) -> None:
        """HistogramViewer plots 2D marginal."""
        import matplotlib.pyplot as plt

        params = {
            "hist_R": np.random.rand(32),
            "hist_G": np.random.rand(32),
            "hist_B": np.random.rand(32),
            "hist_x": np.random.rand(3),
            "hist_y": np.random.rand(3),
            "edges_RGB": np.linspace(0, 1, 33),
            "edges_xy": np.linspace(0, 1, 4),
        }
        viewer = HistogramViewer(params)

        fig = viewer.plot_marginal((0, 1))
        assert fig is not None
        plt.close(fig)

    def test_histogram_model_info(self) -> None:
        """HistogramViewer returns correct model info."""
        params = {
            "hist_R": np.random.rand(32),
            "hist_G": np.random.rand(32),
            "hist_B": np.random.rand(32),
            "hist_x": np.random.rand(3),
            "hist_y": np.random.rand(3),
            "edges_RGB": np.linspace(0, 1, 33),
            "edges_xy": np.linspace(0, 1, 4),
        }
        viewer = HistogramViewer(params)
        info = viewer.get_model_info()

        assert info["type"] == "histogram"


# ── base viewer ──────────────────────────────────────────────


class TestBaseViewer:
    """Tests for BaseViewer abstract class."""

    def test_validate_dims_valid(self) -> None:
        """Valid dimensions pass validation."""
        from modules.view.models.base import BaseViewer

        BaseViewer.validate_dims((0, 1))
        BaseViewer.validate_dims((0, 1, 2))

    def test_validate_dims_invalid_length(self) -> None:
        """Invalid dimension length raises error."""
        from modules.view.models.base import BaseViewer

        with pytest.raises(ValueError):
            BaseViewer.validate_dims((0,))

    def test_validate_dims_invalid_index(self) -> None:
        """Invalid dimension index raises error."""
        from modules.view.models.base import BaseViewer

        with pytest.raises(ValueError):
            BaseViewer.validate_dims((0, 10))

    def test_get_dimension_labels(self) -> None:
        """Dimension labels are correct."""
        from modules.view.models.base import BaseViewer

        assert BaseViewer.get_dimension_labels((0, 1)) == ["R", "G"]
        assert BaseViewer.get_dimension_labels((3, 4)) == ["x", "y"]


# ── FR-10 requirements ────────────────────────────────────────


class TestFR10Compliance:
    """Verify FR-10 requirements are met."""

    def test_load_trained_model(self) -> None:
        """FR-10: Load trained model from .npz."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _create_gmm_model(tmp)
            model_type, obj, bg = load_model(path)
            assert model_type in ("gmm", "histogram")

    def test_marginal_distributions(self) -> None:
        """FR-10: Show marginal distributions."""
        import matplotlib.pyplot as plt

        params = {
            "mu": np.array([[0.2, 0.3], [0.6, 0.7]]),
            "L": np.array(
                [
                    [[0.1, 0], [0, 0.1]],
                    [[0.2, 0], [0, 0.2]],
                ]
            ),
            "alpha": np.array([0.5, 0.5]),
        }
        viewer = GMMViewer(params)

        fig_2d = viewer.plot_marginal((0, 1))
        assert fig_2d is not None
        plt.close(fig_2d)

    def test_2d_projections(self) -> None:
        """FR-10: Support 2D projections."""
        import matplotlib.pyplot as plt

        params = {
            "mu": np.array([[0.2, 0.3, 0.4], [0.6, 0.7, 0.8]]),
            "L": np.array(
                [
                    [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                    [[0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]],
                ]
            ),
            "alpha": np.array([0.5, 0.5]),
        }
        viewer = GMMViewer(params)

        fig = viewer.plot_marginal((0, 1))
        assert fig is not None
        plt.close(fig)

    def test_3d_projections(self) -> None:
        """FR-10: Support 3D projections."""
        import matplotlib.pyplot as plt

        params = {
            "mu": np.array([[0.2, 0.3, 0.4], [0.6, 0.7, 0.8]]),
            "L": np.array(
                [
                    [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                    [[0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]],
                ]
            ),
            "alpha": np.array([0.5, 0.5]),
        }
        viewer = GMMViewer(params)

        fig = viewer.plot_marginal((0, 1, 2))
        assert fig is not None
        plt.close(fig)

    def test_select_dimensions(self) -> None:
        """FR-10: Select which dimensions to observe."""
        assert parse_dims(["R", "G"]) == [0, 1]
        assert parse_dims(["x", "y"]) == [3, 4]
        assert parse_dims(["R", "x"]) == [0, 3]
