# [MODULO: tests/test_performance.py | FUNCIÓN: benchmark_suite | v2.0]
"""Performance benchmarks complying with CON-5 (Google Benchmark equivalent).

Uses pytest-benchmark to measure inference time and resource consumption
for GMM, Histogram, and Feature Extraction components.
"""

import pytest
import numpy as np

from modules.train.gmm import GMMModel
from modules.train.histogram import HistogramModel
from modules.train.feature_extractor import extract_features
from modules.train.gradient import compute_gradient

# Standard VGA resolution for benchmarking
_N_PIXELS = 640 * 480  # 307,200


@pytest.fixture
def gmm_model():
    """Fixture providing an initialized GMM model."""
    rng = np.random.default_rng(42)
    model = GMMModel(k=4, dim=3)
    model.mu = rng.random((4, 3))
    model.l_diag = rng.random((4, 3)) + 0.5
    model.alpha = rng.random(4)
    model.alpha /= model.alpha.sum()
    return model


@pytest.fixture
def random_data():
    """Fixture providing random pixel data."""
    rng = np.random.default_rng(42)
    return rng.random((_N_PIXELS, 3)).astype(np.float64)


@pytest.fixture
def histogram_model():
    """Fixture providing a fitted Histogram model."""
    rng = np.random.default_rng(42)
    data = rng.random((_N_PIXELS, 5))
    model = HistogramModel()
    model.fit(data)
    return model


def test_gmm_inference_speed(benchmark, gmm_model, random_data):
    """Benchmark GMM log-likelihood evaluation (Inference)."""
    # Warmup
    gmm_model.log_likelihood(random_data[:100])

    def run_inference():
        return gmm_model.log_likelihood(random_data)

    # Benchmark execution
    benchmark.pedantic(
        run_inference,
        iterations=1,
        rounds=5,
        warmup_rounds=1
    )


def test_gmm_training_step_speed(benchmark, gmm_model, random_data):
    """Benchmark single GMM gradient descent step (Training)."""
    # Setup params
    mu = gmm_model.mu
    l_diag = gmm_model.l_diag
    alpha = gmm_model.alpha
    lr = 0.01

    def run_training_step():
        return compute_gradient(
            random_data, mu, l_diag, alpha, lr, use_autograd=False
        )

    # Benchmark execution
    benchmark.pedantic(
        run_training_step,
        iterations=1,
        rounds=5,
        warmup_rounds=1
    )


def test_histogram_inference_speed(benchmark, histogram_model):
    """Benchmark Histogram log-likelihood evaluation (Inference)."""
    rng = np.random.default_rng(42)
    data = rng.random((_N_PIXELS, 5))

    # Warmup
    histogram_model.log_likelihood(data[:100])

    def run_inference():
        return histogram_model.log_likelihood(data)

    # Benchmark execution
    benchmark.pedantic(
        run_inference,
        iterations=5,
        rounds=10,
        warmup_rounds=1
    )


def test_feature_extraction_speed(benchmark):
    """Benchmark full feature extraction pipeline."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[:240, :] = 255  # Top half object
    mask[240:260, :] = 128  # Border region

    def run_extraction():
        return extract_features([img], [mask])

    # Benchmark execution
    benchmark.pedantic(
        run_extraction,
        iterations=5,
        rounds=10,
        warmup_rounds=1
    )
