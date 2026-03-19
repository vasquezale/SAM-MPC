# [MODULO: tests/test_view.py | FUNCIÓN: suite | v1.1]
"""Tests for the view module (companion's code adapted).

Validates that view can load models produced by train,
that the covariance convention is correct, and that
plotting functions execute without errors.
"""

import os
import tempfile

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from modules.train.gmm import GMMModel
from modules.train.histogram import HistogramModel
from modules.train.model_serializer import save_model, load_model
from modules.view.data.model_loader import (
    load_model as view_load,
    parse_dims,
)
from modules.view.models.base import BaseViewer
from modules.view.models.gmm_viewer import GMMViewer
from modules.view.models.histogram_viewer import (
    HistogramViewer,
)
from shared.projection import build_projection_matrix


# ── fixtures ─────────────────────────────────────────


@pytest.fixture()
def gmm_model_path() -> str:
    """Create a temp GMM model.npz via train serializer."""
    rng = np.random.default_rng(42)
    mat_a = build_projection_matrix()
    gm_o = GMMModel(k=4, dim=3)
    gm_o.mu = rng.random((4, 3))
    gm_o.l_diag = rng.random((4, 3)) + 0.3
    gm_o.alpha = rng.random(4)
    gm_b = GMMModel(k=4, dim=3)
    gm_b.mu = rng.random((4, 3))
    gm_b.l_diag = rng.random((4, 3)) + 0.3
    gm_b.alpha = rng.random(4)

    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "model.npz")
    save_model(
        path, "gmm", mat_a,
        gm_o.to_dict(), gm_b.to_dict(),
    )
    return path


@pytest.fixture()
def hist_model_path() -> str:
    """Create a temp histogram model.npz."""
    rng = np.random.default_rng(42)
    mat_a = build_projection_matrix()
    data = rng.random((200, 5))
    hm_o = HistogramModel()
    hm_b = HistogramModel()
    hm_o.fit(data)
    hm_b.fit(data)

    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "model.npz")
    save_model(
        path, "histogram", mat_a,
        hm_o.to_dict(), hm_b.to_dict(),
    )
    return path


# ── model_loader compatibility ───────────────────────


class TestViewLoadsTrainModels:
    """View's model_loader reads train's model.npz."""

    def test_load_gmm(
        self, gmm_model_path,
    ) -> None:
        """GMM model loads via view's loader."""
        mtype, obj_p, bg_p = view_load(gmm_model_path)
        assert mtype == "gmm"
        assert "mu" in obj_p
        assert "L" in obj_p
        assert "alpha" in obj_p

    def test_load_histogram(
        self, hist_model_path,
    ) -> None:
        """Histogram model loads via view's loader."""
        mtype, obj_p, bg_p = view_load(
            hist_model_path,
        )
        assert mtype == "histogram"
        assert "hist_R" in obj_p
        assert "edges_RGB" in obj_p


# ── covariance convention ────────────────────────────


class TestCovarianceConvention:
    """Verify Sigma = L @ L.T (not precision)."""

    def test_gmm_viewer_covariance(self) -> None:
        """GMMViewer computes Sigma = L @ L.T."""
        rng = np.random.default_rng(42)
        l_diag = rng.random((3, 3)) + 0.3
        # Build diagonal L matrices
        l_full = np.zeros((3, 3, 3))
        for i in range(3):
            np.fill_diagonal(l_full[i], l_diag[i])

        params = {
            "mu": rng.random((3, 3)),
            "L": l_full,
            "alpha": rng.random(3),
        }
        viewer = GMMViewer(params)

        for k_idx in range(3):
            expected = l_full[k_idx] @ l_full[k_idx].T
            np.testing.assert_allclose(
                viewer.covariances[k_idx],
                expected,
            )

    def test_not_precision_inverse(self) -> None:
        """Covariance is NOT inv(L @ L.T)."""
        l_mat = np.array([
            [[2.0, 0], [0, 3.0]],
        ])
        params = {
            "mu": np.array([[0.0, 0.0]]),
            "L": l_mat,
            "alpha": np.array([0.0]),
        }
        viewer = GMMViewer(params)
        # Sigma should be [[4, 0], [0, 9]]
        # NOT [[0.25, 0], [0, 0.111]]
        assert viewer.covariances[0, 0, 0] == 4.0
        assert viewer.covariances[0, 1, 1] == 9.0


# ── plotting functions ───────────────────────────────


class TestGMMViewerPlot:
    """GMMViewer plotting runs without errors."""

    def test_plot_2d(self) -> None:
        """2D contour plot executes."""
        rng = np.random.default_rng(42)
        l_full = np.zeros((3, 3, 3))
        for i in range(3):
            np.fill_diagonal(
                l_full[i], rng.random(3) + 0.2,
            )
        params = {
            "mu": rng.random((3, 3)),
            "L": l_full,
            "alpha": rng.random(3),
        }
        viewer = GMMViewer(params)
        fig = viewer.plot_marginal((0, 1))
        assert fig is not None
        plt.close(fig)

    def test_get_model_info(self) -> None:
        """Model info returns correct structure."""
        params = {
            "mu": np.zeros((4, 3)),
            "L": np.zeros((4, 3, 3)),
            "alpha": np.zeros(4),
        }
        viewer = GMMViewer(params)
        info = viewer.get_model_info()
        assert info["type"] == "gmm"
        assert info["k_components"] == 4


class TestHistogramViewerPlot:
    """HistogramViewer plotting runs without errors."""

    def test_plot_2d(self) -> None:
        """2D histogram plot executes."""
        rng = np.random.default_rng(42)
        data = rng.random((200, 5))
        hm = HistogramModel()
        hm.fit(data)
        params = hm.to_dict()
        viewer = HistogramViewer(params)
        fig = viewer.plot_marginal((0, 1))
        assert fig is not None
        plt.close(fig)

    def test_get_model_info(self) -> None:
        """Model info returns correct structure."""
        rng = np.random.default_rng(42)
        data = rng.random((200, 5))
        hm = HistogramModel()
        hm.fit(data)
        viewer = HistogramViewer(hm.to_dict())
        info = viewer.get_model_info()
        assert info["type"] == "histogram"
        assert info["dimensions"] == 5
        assert info["bins"]["R"] == 32


# ── base viewer ──────────────────────────────────────


class TestBaseViewer:
    """BaseViewer validation utilities."""

    @pytest.fixture
    def viewer(self) -> GMMViewer:
        """Create a dummy GMM viewer for validation tests."""
        params = {
            "mu": np.zeros((2, 5)),
            "L": np.repeat(np.eye(5)[None, ...], 2, axis=0),
            "alpha": np.zeros(2),
        }
        return GMMViewer(params)

    def test_validate_dims_valid(self, viewer: GMMViewer) -> None:
        """Valid dims pass validation."""
        viewer.validate_dims((0, 1))
        viewer.validate_dims((0, 1, 2))

    def test_validate_dims_invalid_count(self, viewer: GMMViewer) -> None:
        """Single dim raises ValueError."""
        with pytest.raises(ValueError):
            viewer.validate_dims((0,))

    def test_validate_dims_out_of_range(self, viewer: GMMViewer) -> None:
        """Dim >= 5 raises ValueError."""
        with pytest.raises(ValueError):
            viewer.validate_dims((0, 5))

    def test_parse_dims(self) -> None:
        """parse_dims converts strings to indices."""
        result = parse_dims(["R", "G", "B", "Proj 0", "P1", "2"])
        assert result == [0, 1, 2, 0, 1, 2]
