# [MODULO: tests/test_infer.py | FUNCIÓN: suite | v1.1]
"""Tests for the infer module (companion's code).

Validates GMMInference, BayesianRefiner, and feature
extraction against the train module's model format.
Does NOT test camera or GUI (no display in CI).
"""

import os
import tempfile

import cv2
import numpy as np
import pytest

from modules.train.gmm import GMMModel
from modules.train.histogram import HistogramModel
from modules.train.model_serializer import save_model
from modules.infer.engines.gmm_inference import GMMInference
from modules.infer.refinement.bayesian_refiner import (
    BayesianRefiner,
)
from shared.projection import build_projection_matrix


# ── fixtures ─────────────────────────────────────────


@pytest.fixture()
def trained_model_path() -> str:
    """Create a temp GMM model.npz via train serializer."""
    rng = np.random.default_rng(42)
    mat_a = build_projection_matrix()

    gm_o = GMMModel(k=3, dim=3)
    gm_o.mu = rng.random((3, 3))
    gm_o.l_diag = rng.random((3, 3)) + 0.3
    gm_o.alpha = rng.random(3)

    gm_b = GMMModel(k=3, dim=3)
    gm_b.mu = rng.random((3, 3)) + 0.5
    gm_b.l_diag = rng.random((3, 3)) + 0.3
    gm_b.alpha = rng.random(3)

    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "model.npz")
    save_model(
        path, "gmm", mat_a,
        gm_o.to_dict(), gm_b.to_dict(),
    )
    return path


@pytest.fixture()
def inference_engine(trained_model_path) -> GMMInference:
    """Build GMMInference from a trained model."""
    mat_a = build_projection_matrix()
    return GMMInference(trained_model_path, mat_a)


def _make_bgr_frame(
    height: int = 60,
    width: int = 80,
    seed: int = 42,
) -> np.ndarray:
    """Create a synthetic BGR frame."""
    rng = np.random.default_rng(seed)
    return rng.integers(
        0, 256, (height, width, 3), dtype=np.uint8,
    )


# ── GMMInference loading ─────────────────────────────


class TestGMMInferenceLoading:
    """GMMInference loads train's model.npz correctly."""

    def test_loads_without_error(
        self, trained_model_path,
    ) -> None:
        """Model loads and initialises."""
        mat_a = build_projection_matrix()
        engine = GMMInference(trained_model_path, mat_a)
        assert engine.model_obj is not None
        assert engine.model_bg is not None

    def test_file_not_found(self) -> None:
        """Missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            GMMInference("nonexistent.npz", None)

    def test_loads_projection_from_model(
        self, trained_model_path,
    ) -> None:
        """If no A given, loads from model.npz."""
        engine = GMMInference(
            trained_model_path, None,
        )
        assert engine.mat_a is not None
        assert engine.mat_a.shape == (3, 5)


# ── feature extraction ────────────────────────────────


class TestFeatureExtraction:
    """Feature extraction produces correct shapes."""

    def test_features_shape_projected(
        self, inference_engine,
    ) -> None:
        """With projection, features are (N, 3)."""
        frame = _make_bgr_frame(60, 80)
        features = inference_engine._extract_features(
            frame,
        )
        assert features.shape == (60 * 80, 3)

    def test_features_shape_unprojected(
        self, trained_model_path,
    ) -> None:
        """Without projection, features are (N, 5)."""
        engine = GMMInference(trained_model_path, None)
        engine.mat_a = None
        frame = _make_bgr_frame(60, 80)
        features = engine._extract_features(frame)
        assert features.shape == (60 * 80, 5)

    def test_features_no_nan(
        self, inference_engine,
    ) -> None:
        """Features contain no NaN or Inf."""
        frame = _make_bgr_frame(30, 40)
        features = inference_engine._extract_features(
            frame,
        )
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))


# ── prediction ────────────────────────────────────────


class TestPrediction:
    """GMMInference.predict produces valid maps."""

    def test_predict_shape(
        self, inference_engine,
    ) -> None:
        """Output shape matches input spatial dims."""
        frame = _make_bgr_frame(60, 80)
        prob = inference_engine.predict(frame)
        assert prob.shape == (60, 80)

    def test_predict_range(
        self, inference_engine,
    ) -> None:
        """Probability values are in [0, 1]."""
        frame = _make_bgr_frame(60, 80)
        prob = inference_engine.predict(frame)
        assert prob.min() >= 0.0
        assert prob.max() <= 1.0

    def test_predict_dtype(
        self, inference_engine,
    ) -> None:
        """Output is float32."""
        frame = _make_bgr_frame(60, 80)
        prob = inference_engine.predict(frame)
        assert prob.dtype == np.float32

    def test_predict_no_nan(
        self, inference_engine,
    ) -> None:
        """No NaN in output."""
        frame = _make_bgr_frame(60, 80)
        prob = inference_engine.predict(frame)
        assert not np.any(np.isnan(prob))

    def test_predict_with_prior(
        self, inference_engine,
    ) -> None:
        """Setting prior changes the output."""
        frame = _make_bgr_frame(60, 80)
        prob_no_prior = inference_engine.predict(
            frame,
        )

        prior = np.full(
            (60, 80), 0.9, dtype=np.float32,
        )
        inference_engine.set_prior(prior)
        prob_with_prior = inference_engine.predict(
            frame,
        )
        inference_engine.clear_prior()

        diff = np.abs(
            prob_with_prior - prob_no_prior,
        ).mean()
        assert diff > 1e-6


# ── BayesianRefiner ───────────────────────────────────


class TestBayesianRefiner:
    """BayesianRefiner refinement logic."""

    def test_refine_shape(self) -> None:
        """Output shape matches input."""
        refiner = BayesianRefiner(
            kernel_size=5, sigma=1.0,
        )
        prob = np.random.rand(60, 80).astype(
            np.float32,
        )
        result = refiner.refine(prob, iterations=3)
        assert result.shape == (60, 80)

    def test_refine_range(self) -> None:
        """Refined values stay in [0, 1]."""
        refiner = BayesianRefiner(
            kernel_size=5, sigma=1.0,
        )
        prob = np.random.rand(60, 80).astype(
            np.float32,
        )
        result = refiner.refine(prob, iterations=3)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_zero_iterations(self) -> None:
        """Zero iterations returns input unchanged."""
        refiner = BayesianRefiner()
        prob = np.random.rand(60, 80).astype(
            np.float32,
        )
        result = refiner.refine(prob, iterations=0)
        np.testing.assert_array_equal(result, prob)

    def test_refine_modifies_map(self) -> None:
        """Refinement changes the probability map."""
        refiner = BayesianRefiner(
            kernel_size=5, sigma=1.0,
        )
        prob = np.random.rand(60, 80).astype(
            np.float32,
        )
        result = refiner.refine(prob, iterations=3)
        diff = np.abs(result - prob).mean()
        assert diff > 1e-6

    def test_kernel_odd(self) -> None:
        """Even kernel size gets corrected to odd."""
        refiner = BayesianRefiner(
            kernel_size=4, sigma=1.0,
        )
        assert refiner.kernel_size % 2 == 1

    def test_smooth_shape_and_dtype(self) -> None:
        """smooth() preserves shape and returns float32."""
        refiner = BayesianRefiner(
            kernel_size=5, sigma=1.0,
        )
        prob = np.random.rand(60, 80).astype(np.float32)
        result = refiner.smooth(prob)
        assert result.shape == (60, 80)
        assert result.dtype == np.float32

    def test_smooth_modifies_values(self) -> None:
        """smooth() changes pixel values (not identity)."""
        refiner = BayesianRefiner(
            kernel_size=5, sigma=1.0,
        )
        prob = np.random.rand(60, 80).astype(np.float32)
        result = refiner.smooth(prob)
        assert not np.allclose(result, prob)
