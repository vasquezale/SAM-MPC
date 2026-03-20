"""Histogram inference engine implementation.

Provides real-time inference using trained histogram models.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from modules.infer.interfaces.inference import IInference
from modules.train.histogram import HistogramModel
from modules.train.model_serializer import (
    load_model as _load_standardized_model,
)


class HistogramInference(IInference):
    """Inference engine using histogram models.

    Uses trained histogram models for object/background
    classification. Always operates in 5D (no projection).
    """

    def __init__(self, model_path: str) -> None:
        """Initialize histogram inference engine.

        Args:
            model_path: Path to trained model .npz file.
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )
        self._prior: Optional[np.ndarray] = None
        self._cached_h: int = 0
        self._cached_w: int = 0
        self._x_flat: Optional[np.ndarray] = None
        self._y_flat: Optional[np.ndarray] = None
        self._load_models()

    def _load_models(self) -> None:
        """Load histogram models from file."""
        model_dict = _load_standardized_model(
            str(self.model_path)
        )
        self.model_obj = HistogramModel.from_dict(
            model_dict["histogram_objeto"]
        )
        self.model_bg = HistogramModel.from_dict(
            model_dict["histogram_fondo"]
        )

    def _extract_features(
        self, frame: np.ndarray,
    ) -> np.ndarray:
        """Extract 5D features from frame.

        Args:
            frame: BGR uint8 array (H, W, 3).

        Returns:
            float64 array (H*W, 5).
        """
        h_img, w_img = frame.shape[:2]

        if (h_img != self._cached_h
                or w_img != self._cached_w):
            dx = max(w_img - 1, 1)
            dy = max(h_img - 1, 1)
            cols = np.arange(
                w_img, dtype=np.float64
            ) / dx
            rows = np.arange(
                h_img, dtype=np.float64
            ) / dy
            xg, yg = np.meshgrid(cols, rows)
            self._x_flat = xg.ravel()
            self._y_flat = yg.ravel()
            self._cached_h = h_img
            self._cached_w = w_img

        rgb = frame[:, :, ::-1].reshape(
            -1, 3
        ).astype(np.float64) / 255.0

        return np.column_stack(
            (rgb, self._x_flat, self._y_flat)
        )

    def predict(
        self, frame: np.ndarray,
    ) -> np.ndarray:
        """Predict probability map for the given frame.

        Args:
            frame: BGR uint8 array (H, W, 3).

        Returns:
            Probability map (H, W) in [0, 1].
        """
        h_img, w_img = frame.shape[:2]
        features = self._extract_features(frame)

        ll_obj = self.model_obj.log_likelihood(
            features
        )
        ll_bg = self.model_bg.log_likelihood(features)

        max_ll = np.maximum(ll_obj, ll_bg)
        p_obj = np.exp(ll_obj - max_ll)
        p_bg = np.exp(ll_bg - max_ll)
        prob = p_obj / (p_obj + p_bg + 1e-12)

        if self._prior is not None:
            prior = np.maximum(
                self._prior.ravel(), 1e-12
            )
            anti = np.maximum(1.0 - prior, 1e-12)
            prob = (prob * prior) / (
                prob * prior + (1.0 - prob) * anti
            )

        prob = prob.reshape(h_img, w_img)
        return np.clip(prob, 0, 1).astype(np.float32)

    def set_prior(
        self, prior: np.ndarray,
    ) -> None:
        """Set spatial prior distribution."""
        self._prior = prior

    def clear_prior(self) -> None:
        """Clear the spatial prior."""
        self._prior = None