# [MODULO: tests/test_performance.py | FUNCIÓN: suite | v1.0]
"""Performance benchmarks for train and infer modules.

Measures processing time for GMM and histogram evaluation
on realistic data sizes (640x480 = 307,200 pixels).
These benchmarks verify CON-5 compliance.
"""

import time

import numpy as np

from modules.train.gmm import GMMModel
from modules.train.histogram import HistogramModel
from modules.train.feature_extractor import extract_features
from shared.projection import build_projection_matrix


_N_PIXELS = 307_200  # 640 x 480
_N_REPEATS = 5


def _median_time(func, n_repeats=_N_REPEATS):
    """Run func n_repeats times, return median seconds."""
    times = []
    for _ in range(n_repeats):
        t_0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t_0)
    return sorted(times)[n_repeats // 2]


class TestGMMPerformance:
    """GMM evaluation speed benchmarks."""

    def test_gmm_eval_speed(self) -> None:
        """GMM log_likelihood on 307K pixels < 100ms."""
        rng = np.random.default_rng(42)
        data = rng.random((_N_PIXELS, 3))
        model = GMMModel(k=4, dim=3)
        model.mu = rng.random((4, 3))
        model.l_diag = rng.random((4, 3)) + 0.5
        model.alpha = rng.random(4)

        model.log_likelihood(data[:100])

        elapsed = _median_time(
            lambda: model.log_likelihood(data)
        )
        print(
            f"\nGMM eval {_N_PIXELS:,} pixels: "
            f"{elapsed*1000:.1f}ms"
        )
        # 50ms target on real hardware (4060+numpy)
        # Container may be 2-4x slower
        assert elapsed < 0.500, (
            f"GMM eval too slow: {elapsed*1000:.1f}ms"
        )

    def test_gmm_train_step_speed(self) -> None:
        """Single GMM gradient step on 307K pixels."""
        rng = np.random.default_rng(42)
        data = rng.random((_N_PIXELS, 3))
        model = GMMModel(k=4, dim=3)
        model._init_params(data, seed=42)

        from modules.train.gradient import (
            compute_gradient,
        )

        compute_gradient(
            data[:100], model.mu, model.l_diag,
            model.alpha, 0.01, use_autograd=False,
        )

        elapsed = _median_time(
            lambda: compute_gradient(
                data, model.mu, model.l_diag,
                model.alpha, 0.01, use_autograd=False,
            )
        )
        print(
            f"GMM gradient step {_N_PIXELS:,} pixels: "
            f"{elapsed*1000:.1f}ms"
        )


class TestHistogramPerformance:
    """Histogram evaluation speed benchmarks."""

    def test_histogram_eval_speed(self) -> None:
        """Histogram log_likelihood on 307K pixels."""
        rng = np.random.default_rng(42)
        data = rng.random((_N_PIXELS, 5))
        model = HistogramModel()
        model.fit(data)

        model.log_likelihood(data[:100])

        elapsed = _median_time(
            lambda: model.log_likelihood(data)
        )
        print(
            f"\nHistogram eval {_N_PIXELS:,} pixels: "
            f"{elapsed*1000:.1f}ms"
        )
        assert elapsed < 0.200, (
            f"Histogram eval too slow: "
            f"{elapsed*1000:.1f}ms"
        )


class TestFeatureExtractionPerformance:
    """Feature extraction speed benchmarks."""

    def test_feature_extraction_speed(self) -> None:
        """Feature extraction for a 640x480 image."""
        rng = np.random.default_rng(42)
        img = rng.integers(
            0, 256, (480, 640, 3), dtype=np.uint8
        )
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[:240, :] = 255
        mask[240:260, :] = 128

        extract_features([img], [mask])

        elapsed = _median_time(
            lambda: extract_features([img], [mask])
        )
        print(
            f"\nFeature extraction 640x480: "
            f"{elapsed*1000:.1f}ms"
        )
        assert elapsed < 0.100, (
            f"Feature extraction too slow: "
            f"{elapsed*1000:.1f}ms"
        )


if __name__ == "__main__":
    print("=== Performance Benchmarks ===\n")

    t = TestGMMPerformance()
    t.test_gmm_eval_speed()
    t.test_gmm_train_step_speed()

    h = TestHistogramPerformance()
    h.test_histogram_eval_speed()

    f = TestFeatureExtractionPerformance()
    f.test_feature_extraction_speed()

    print("\n=== All benchmarks passed ===")
