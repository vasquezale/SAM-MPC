"""GMM inference engine implementation.

Provides real-time inference using trained GMM models.
"""

from pathlib import Path
from typing import Optional

import numpy as np



from modules.infer.interfaces.inference import IInference
from modules.train.gmm import GMMModel


from modules.train.model_serializer import load_model as _load_standardized_model


class GMMInference(IInference):
    """Inference engine using Gaussian Mixture Models.

    Uses trained GMM models for object/background classification.
    """

    def __init__(
        self,
        model_path: str,
        projection_matrix: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize GMM inference engine.

        Args:
            model_path: Path to the trained model .npz file.
            projection_matrix: Optional projection matrix A (3x5).
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.mat_a = projection_matrix
        self._prior: Optional[np.ndarray] = None
        self._load_models()

    def _load_models(self) -> None:
        """Load GMM models from file using the standardized serializer."""
        model_dict = _load_standardized_model(str(self.model_path))

        # Load object model
        obj_params = model_dict["gmm_objeto"]
        self.model_obj = GMMModel.from_dict(obj_params)

        # Load background model
        bg_params = model_dict["gmm_fondo"]
        self.model_bg = GMMModel.from_dict(bg_params)

        # Update A if present in the model and not provided
        if self.mat_a is None and "A" in model_dict:
            self.mat_a = model_dict["A"]

    def _extract_features(self, frame: np.ndarray) -> np.ndarray:
        """Extract features from frame.

        Args:
            frame: Input frame (H, W, 3) in BGR format.

        Returns:
            Feature array (N, D) where D is 5 or 3.
        """
        h, w = frame.shape[:2]

        rgb = frame.astype(np.float32) / 255.0

        x_coords, y_coords = np.meshgrid(
            np.linspace(0, 1, w),
            np.linspace(0, 1, h),
        )

        features = np.stack(
            [
                rgb[:, :, 2],
                rgb[:, :, 1],
                rgb[:, :, 0],
                x_coords,
                y_coords,
            ],
            axis=-1,
        )

        if self.mat_a is not None:
            features_3d = np.tensordot(features, self.mat_a.T, axes=1)
            return features_3d.reshape(-1, 3)

        return features.reshape(-1, 5)

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """Predict probability map for the given frame.

        Args:
            frame: Input frame (H, W, 3) in BGR format.

        Returns:
            Probability map (H, W) in range [0, 1].
        """
        h, w = frame.shape[:2]
        features = self._extract_features(frame)

        ll_obj = self.model_obj.log_likelihood(features)
        ll_bg = self.model_bg.log_likelihood(features)

        ll_obj_2d = ll_obj.reshape(h, w)
        ll_bg_2d = ll_bg.reshape(h, w)

        max_ll = np.maximum(ll_obj_2d, ll_bg_2d)
        prob = np.exp(ll_obj_2d - max_ll) / (
            np.exp(ll_obj_2d - max_ll) + np.exp(ll_bg_2d - max_ll)
        )

        if self._prior is not None:
            prior = np.maximum(self._prior, 1e-12)
            anti_prior = np.maximum(1.0 - self._prior, 1e-12)
            prob = (prob * prior) / (
                prob * prior + (1.0 - prob) * anti_prior
            )

        return np.clip(prob, 0, 1).astype(np.float32)

    def set_prior(self, prior: np.ndarray) -> None:
        """Set spatial prior distribution.

        Args:
            prior: Prior probability map (H, W) in range [0, 1].
        """
        self._prior = prior

    def clear_prior(self) -> None:
        """Clear the spatial prior."""
        self._prior = None
