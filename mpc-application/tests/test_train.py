# [MODULO: tests/test_train.py | FUNCIÓN: suite | v1.0]
"""TDD test suite for the train module.

Covers: feature extraction, class balancing, histogram model,
GMM model, model serialisation, and contract integration.
"""

import os
import tempfile

import numpy as np
import pytest

from modules.train.feature_extractor import (
    extract_features,
    balance_classes,
)
from modules.train.histogram import HistogramModel
from modules.train.gmm import (
    GMMModel,
    compute_cost,
    compute_responsibilities,
    softmax,
)
from modules.train.model_serializer import (
    save_model,
    load_model,
)
from shared.contracts import validate_model
from shared.projection import build_projection_matrix
from modules.train.gradient import compute_gradient


# ── helpers ──────────────────────────────────────────────────


def _make_image_mask(
    height: int = 10,
    width: int = 10,
    n_obj: int = 50,
    n_bg: int = 30,
    n_border: int = 20,
    seed: int = 42,
) -> tuple:
    """Create a synthetic image + mask pair.

    Returns:
        (image, mask) with specified pixel class counts.
    """
    rng = np.random.default_rng(seed)
    total = height * width
    assert n_obj + n_bg + n_border == total

    img = rng.integers(
        0, 256, size=(height, width, 3), dtype=np.uint8
    )
    flat = np.zeros(total, dtype=np.uint8)
    flat[:n_obj] = 255
    flat[n_obj : n_obj + n_bg] = 0
    flat[n_obj + n_bg :] = 128
    rng.shuffle(flat)
    mask = flat.reshape(height, width)
    return img, mask


# ── feature_extractor ────────────────────────────────────────


class TestFeatureExtractor:
    """Tests for extract_features and balance_classes."""

    def test_shape_correct(self) -> None:
        """Object and background shapes match counts."""
        img, mask = _make_image_mask(
            10, 10, n_obj=50, n_bg=30, n_border=20,
        )
        obj, bg = extract_features([img], [mask])
        assert obj.shape == (50, 5)
        assert bg.shape == (30, 5)

    def test_normalisation_range(self) -> None:
        """All features must be in [0, 1]."""
        img, mask = _make_image_mask()
        obj, bg = extract_features([img], [mask])
        for arr in (obj, bg):
            if arr.shape[0] > 0:
                assert arr.min() >= 0.0
                assert arr.max() <= 1.0

    def test_border_pixels_excluded(self) -> None:
        """No pixel with mask==128 appears in output."""
        img, mask = _make_image_mask(
            10, 10, n_obj=40, n_bg=40, n_border=20,
        )
        obj, bg = extract_features([img], [mask])
        total_pixels = obj.shape[0] + bg.shape[0]
        border_count = np.sum(mask == 128)
        all_pixels = mask.size
        assert total_pixels == all_pixels - border_count

    def test_multiple_images(self) -> None:
        """Accumulates pixels from multiple images."""
        img1, mask1 = _make_image_mask(
            5, 5, n_obj=15, n_bg=5, n_border=5,
        )
        img2, mask2 = _make_image_mask(
            5, 5, n_obj=10, n_bg=10, n_border=5,
            seed=99,
        )
        obj, bg = extract_features(
            [img1, img2], [mask1, mask2]
        )
        assert obj.shape[0] == 25  # 15 + 10
        assert bg.shape[0] == 15   # 5 + 10

    def test_spatial_coords_corners(self) -> None:
        """Corner pixels have correct x, y values."""
        img = np.zeros((3, 4, 3), dtype=np.uint8)
        mask = np.full((3, 4), 255, dtype=np.uint8)
        obj, _ = extract_features([img], [mask])
        # Top-left: x=0, y=0
        tl = obj[0]
        assert tl[3] == pytest.approx(0.0)
        assert tl[4] == pytest.approx(0.0)
        # Bottom-right: x=1, y=1
        br = obj[-1]
        assert br[3] == pytest.approx(1.0)
        assert br[4] == pytest.approx(1.0)


class TestBalanceClasses:
    """Tests for class balancing."""

    def test_balanced_output(self) -> None:
        """After balancing, both classes have same size."""
        rng = np.random.default_rng(42)
        obj = rng.random((100, 5))
        bg = rng.random((60, 5))
        b_obj, b_bg = balance_classes(obj, bg, seed=42)
        assert b_obj.shape[0] == b_bg.shape[0] == 60

    def test_reproducible(self) -> None:
        """Same seed produces identical results."""
        rng = np.random.default_rng(42)
        obj = rng.random((100, 5))
        bg = rng.random((60, 5))
        r1 = balance_classes(obj, bg, seed=42)
        r2 = balance_classes(obj, bg, seed=42)
        np.testing.assert_array_equal(r1[0], r2[0])


# ── projection A ──────────────────────────────────────────────


class TestProjectionIntegration:
    """Integration: projection applied to features."""

    def test_projected_shape(self) -> None:
        """With A, features go from (N,5) to (N,3)."""
        mat_a = build_projection_matrix()
        img, mask = _make_image_mask()
        obj, _ = extract_features([img], [mask])
        projected = (mat_a @ obj.T).T
        assert projected.shape == (obj.shape[0], 3)

    def test_unprojected_shape(self) -> None:
        """Without A, features remain (N, 5)."""
        img, mask = _make_image_mask()
        obj, _ = extract_features([img], [mask])
        assert obj.shape[1] == 5


# ── histogram ─────────────────────────────────────────────────


class TestHistogram:
    """Tests for HistogramModel."""

    def test_fit_and_shape(self) -> None:
        """Fitted model has correct histogram shapes."""
        rng = np.random.default_rng(42)
        data = rng.random((200, 5))
        model = HistogramModel()
        model.fit(data)
        d = model.to_dict()
        assert d["hist_R"].shape == (32,)
        assert d["hist_x"].shape == (3,)
        assert d["edges_RGB"].shape == (33,)
        assert d["edges_xy"].shape == (4,)

    def test_log_likelihood_shape(self) -> None:
        """Log-likelihood output matches input rows."""
        rng = np.random.default_rng(42)
        data = rng.random((200, 5))
        model = HistogramModel()
        model.fit(data)
        ll = model.log_likelihood(data[:50])
        assert ll.shape == (50,)

    def test_roundtrip(self) -> None:
        """to_dict → from_dict preserves model."""
        rng = np.random.default_rng(42)
        data = rng.random((200, 5))
        model = HistogramModel()
        model.fit(data)
        d = model.to_dict()
        restored = HistogramModel.from_dict(d)
        ll1 = model.log_likelihood(data[:10])
        ll2 = restored.log_likelihood(data[:10])
        np.testing.assert_allclose(ll1, ll2)

    def test_normalised(self) -> None:
        """Each histogram sums to approximately 1."""
        rng = np.random.default_rng(42)
        data = rng.random((500, 5))
        model = HistogramModel()
        model.fit(data)
        for name in ("R", "G", "B", "x", "y"):
            s = model.histograms[name].sum()
            assert s == pytest.approx(1.0, abs=1e-10)


# ── GMM ───────────────────────────────────────────────────────


class TestGMM:
    """Tests for GMMModel."""

    def test_softmax_sums_to_one(self) -> None:
        """Softmax output sums to 1."""
        alpha = np.array([1.0, 2.0, 3.0])
        w = softmax(alpha)
        assert w.sum() == pytest.approx(1.0)
        assert np.all(w > 0)

    def test_log_likelihood_shape(self) -> None:
        """Log-likelihood returns (N,)."""
        model = GMMModel(k=3, dim=3)
        rng = np.random.default_rng(42)
        model.mu = rng.random((3, 3))
        model.l_diag = np.ones((3, 3))
        data = rng.random((100, 3))
        ll = model.log_likelihood(data)
        assert ll.shape == (100,)

    def test_responsibilities_sum_to_one(self) -> None:
        """Responsibilities sum to 1 across components."""
        rng = np.random.default_rng(42)
        data = rng.random((50, 3))
        mu = rng.random((3, 3))
        l_d = np.ones((3, 3)) * 0.5
        alpha = np.zeros(3)
        gamma = compute_responsibilities(
            data, mu, l_d, alpha,
        )
        row_sums = gamma.sum(axis=1)
        np.testing.assert_allclose(
            row_sums, 1.0, atol=1e-10,
        )

    def test_fit_cost_decreases(self) -> None:
        """Cost should generally decrease during training."""
        rng = np.random.default_rng(42)
        data = rng.random((300, 3))
        model = GMMModel(k=3, dim=3)
        history = model.fit(
            data,
            lambda_reg=0.001,
            lr=0.005,
            n_iter=30,
            seed=42,
            use_autograd=False,
        )
        # First half average should be > second half
        mid = len(history) // 2
        avg_first = np.mean(history[:mid])
        avg_second = np.mean(history[mid:])
        assert avg_second < avg_first

    def test_to_dict_contract(self) -> None:
        """to_dict produces valid shapes for contract."""
        model = GMMModel(k=4, dim=3)
        d = model.to_dict()
        assert d["alpha"].shape == (4,)
        assert d["mu"].shape == (4, 3)
        assert d["L"].shape == (4, 3, 3)

    def test_roundtrip(self) -> None:
        """to_dict → from_dict preserves model."""
        rng = np.random.default_rng(42)
        model = GMMModel(k=3, dim=3)
        model.mu = rng.random((3, 3))
        model.l_diag = rng.random((3, 3)) + 0.5
        model.alpha = rng.random(3)
        d = model.to_dict()
        restored = GMMModel.from_dict(d)
        np.testing.assert_allclose(
            restored.mu, model.mu,
        )
        np.testing.assert_allclose(
            restored.l_diag, model.l_diag,
        )

    def test_diagonal_L_serialised(self) -> None:
        """L in to_dict is diagonal for each component."""
        model = GMMModel(k=3, dim=3)
        model.l_diag = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ])
        d = model.to_dict()
        for i in range(3):
            off_diag = d["L"][i] - np.diag(
                np.diag(d["L"][i])
            )
            assert np.allclose(off_diag, 0.0)


# ── model serialiser ──────────────────────────────────────────


class TestModelSerializer:
    """Tests for save_model and load_model."""

    def test_gmm_save_load_roundtrip(self) -> None:
        """Save and load a GMM model.npz."""
        model = GMMModel(k=4, dim=3)
        rng = np.random.default_rng(42)
        model.mu = rng.random((4, 3))
        model.l_diag = rng.random((4, 3)) + 0.5
        model.alpha = rng.random(4)
        mat_a = build_projection_matrix()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.npz")
            save_model(
                path, "gmm", mat_a,
                model.to_dict(), model.to_dict(),
            )
            loaded = load_model(path)

        assert str(loaded["model_type"]) == "gmm"
        assert str(loaded["version"]) == "1.0"
        np.testing.assert_allclose(
            loaded["A"], mat_a,
        )

    def test_histogram_save_load_roundtrip(self) -> None:
        """Save and load a histogram model.npz."""
        rng = np.random.default_rng(42)
        data = rng.random((200, 5))
        hist = HistogramModel()
        hist.fit(data)
        mat_a = build_projection_matrix()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.npz")
            save_model(
                path, "histogram", mat_a,
                hist.to_dict(), hist.to_dict(),
            )
            loaded = load_model(path)

        assert str(loaded["model_type"]) == "histogram"
        validate_model(loaded)

    def test_atomic_write_no_temp_file(self) -> None:
        """No .tmp.npz remains after successful save."""
        model = GMMModel(k=4, dim=3)
        mat_a = build_projection_matrix()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.npz")
            save_model(
                path, "gmm", mat_a,
                model.to_dict(), model.to_dict(),
            )
            files = os.listdir(tmp)
            tmp_files = [
                f for f in files if f.endswith(".tmp.npz")
            ]
            assert len(tmp_files) == 0
            assert "model.npz" in files

    def test_validate_model_called(self) -> None:
        """Invalid model raises AssertionError on save."""
        bad_a = np.zeros((5, 3))  # wrong shape
        model = GMMModel(k=4, dim=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.npz")
            with pytest.raises(AssertionError):
                save_model(
                    path, "gmm", bad_a,
                    model.to_dict(), model.to_dict(),
                )


# ── gradient verification ─────────────────────────────────────


class TestGradient:
    """Analytical gradient vs finite differences."""

    def test_gradient_mu_finite_diff(self) -> None:
        """Analytical grad_mu matches finite differences."""
        rng = np.random.default_rng(42)
        data = rng.random((50, 3))
        mu = rng.random((3, 3))
        l_d = np.ones((3, 3)) * 0.5
        alpha = np.zeros(3)
        lam = 0.01

        _, g_mu, _, _ = compute_gradient(
            data, mu, l_d, alpha, lam,
            use_autograd=False,
        )

        eps = 1e-5
        g_num = np.zeros_like(mu)
        for k in range(mu.shape[0]):
            for d in range(mu.shape[1]):
                mu_p = mu.copy()
                mu_m = mu.copy()
                mu_p[k, d] += eps
                mu_m[k, d] -= eps
                c_p = compute_cost(
                    data, mu_p, l_d, alpha, lam,
                )
                c_m = compute_cost(
                    data, mu_m, l_d, alpha, lam,
                )
                g_num[k, d] = (c_p - c_m) / (2 * eps)

        np.testing.assert_allclose(
            g_mu, g_num, atol=1e-4,
        )

    def test_gradient_l_finite_diff(self) -> None:
        """Analytical grad_l matches finite differences."""
        rng = np.random.default_rng(42)
        data = rng.random((50, 3))
        mu = rng.random((3, 3))
        l_d = np.ones((3, 3)) * 0.5
        alpha = np.zeros(3)
        lam = 0.01

        _, _, g_l, _ = compute_gradient(
            data, mu, l_d, alpha, lam,
            use_autograd=False,
        )

        eps = 1e-5
        g_num = np.zeros_like(l_d)
        for k in range(l_d.shape[0]):
            for d in range(l_d.shape[1]):
                l_p = l_d.copy()
                l_m = l_d.copy()
                l_p[k, d] += eps
                l_m[k, d] -= eps
                c_p = compute_cost(
                    data, mu, l_p, alpha, lam,
                )
                c_m = compute_cost(
                    data, mu, l_m, alpha, lam,
                )
                g_num[k, d] = (c_p - c_m) / (2 * eps)

        np.testing.assert_allclose(
            g_l, g_num, atol=1e-4,
        )

    def test_gradient_alpha_finite_diff(self) -> None:
        """Analytical grad_alpha matches finite diffs."""
        rng = np.random.default_rng(42)
        data = rng.random((50, 3))
        mu = rng.random((3, 3))
        l_d = np.ones((3, 3)) * 0.5
        alpha = rng.random(3)
        lam = 0.01

        _, _, _, g_alpha = compute_gradient(
            data, mu, l_d, alpha, lam,
            use_autograd=False,
        )

        eps = 1e-5
        g_num = np.zeros_like(alpha)
        for k in range(alpha.shape[0]):
            a_p = alpha.copy()
            a_m = alpha.copy()
            a_p[k] += eps
            a_m[k] -= eps
            c_p = compute_cost(
                data, mu, l_d, a_p, lam,
            )
            c_m = compute_cost(
                data, mu, l_d, a_m, lam,
            )
            g_num[k] = (c_p - c_m) / (2 * eps)

        np.testing.assert_allclose(
            g_alpha, g_num, atol=1e-4,
        )


# ── NFR-3 separation monitoring ───────────────────────────────


class TestNFR3SeparationMonitoring:
    """NFR-3: minimum mean separation monitoring in fit()."""

    def test_violation_warning_printed(
        self, capsys,
    ) -> None:
        """Warning printed when delta_min exceeds separation."""
        rng = np.random.default_rng(42)
        data = rng.random((100, 3))
        model = GMMModel(k=3, dim=3)
        # delta_min=100 is always violated for data in [0,1]
        model.fit(
            data, n_iter=5, delta_min=100.0,
            seed=42,
        )
        out = capsys.readouterr().out
        assert "[NFR-3]" in out

    def test_no_warning_when_disabled(
        self, capsys,
    ) -> None:
        """No warning when delta_min=0 (monitoring off)."""
        rng = np.random.default_rng(42)
        data = rng.random((100, 3))
        model = GMMModel(k=3, dim=3)
        model.fit(
            data, n_iter=5, delta_min=0.0,
            seed=42,
        )
        out = capsys.readouterr().out
        assert "[NFR-3]" not in out
