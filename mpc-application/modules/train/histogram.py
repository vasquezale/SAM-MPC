# [MODULO: modules/train/histogram.py | v1.0]
"""Marginal histogram model for object / background.

Estimates five independent 1-D histograms — one per feature
dimension:
  * R, G, B  →  32 bins each  (chromatic)
  * x, y     →   3 bins each  (spatial)

All histograms are normalised so that bin values sum to 1
(i.e. they approximate marginal probability densities).

The serialised dictionary matches the contract in
shared/contracts.py for ``model_type == 'histogram'``.
"""

from typing import Dict, Tuple

import numpy as np


class HistogramModel:
    """Independent marginal histogram density estimator.

    Attributes:
        bins_color: Number of bins for R, G, B dimensions.
        bins_spatial: Number of bins for x, y dimensions.
        histograms: Dict mapping dimension names to
            normalised bin counts.
        edges: Dict mapping dimension names to bin edge
            arrays.
    """

    def __init__(
        self,
        bins_color: int = 32,
        bins_spatial: int = 3,
    ) -> None:
        """Initialize histogram model.

        Args:
            bins_color: Bins for each color channel (R, G, B).
            bins_spatial: Bins for each spatial coord (x, y).
        """
        self.bins_color = bins_color
        self.bins_spatial = bins_spatial
        self.histograms: Dict[str, np.ndarray] = {}
        self.edges: Dict[str, np.ndarray] = {}
        self._fitted = False

    def fit(self, data: np.ndarray) -> None:
        """Estimate marginal histograms from data.

        Args:
            data: Array of shape (N, D) where D is 3
                (projected) or 5 (full feature space).
                Values are expected in [0, 1].
        """
        dim = data.shape[1]
        names, bins = _dim_config(
            dim, self.bins_color, self.bins_spatial
        )

        for i, (name, n_bins) in enumerate(
            zip(names, bins)
        ):
            col = data[:, i]
            hist, edge = np.histogram(
                col,
                bins=n_bins,
                range=(0.0, 1.0),
            )
            total = hist.sum()
            if total > 0:
                hist = hist.astype(np.float64) / total
            else:
                hist = hist.astype(np.float64)
            self.histograms[name] = hist
            self.edges[name] = edge

        self._fitted = True

    def log_likelihood(self, data: np.ndarray) -> np.ndarray:
        """Evaluate log p(x) for each data point.

        Assumes independence across dimensions, so
        log p(x) = sum_d log p_d(x_d).  Fully vectorised.

        Args:
            data: Array of shape (N, D).

        Returns:
            Array of shape (N,) with log-likelihood values.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted yet.")

        dim = data.shape[1]
        names, _ = _dim_config(dim)
        log_p = np.zeros(data.shape[0], dtype=np.float64)

        for i, name in enumerate(names):
            hist = self.histograms[name]
            edge = self.edges[name]
            col = data[:, i]

            # Digitise maps values to bin indices
            idx = np.digitize(col, edge) - 1
            idx = np.clip(idx, 0, len(hist) - 1)

            probs = hist[idx]
            probs = np.maximum(probs, 1e-12)
            log_p += np.log(probs)

        return log_p

    def to_dict(self) -> Dict[str, np.ndarray]:
        """Serialise for model.npz contract.

        Returns:
            Dictionary with keys matching the histogram
            contract: hist_R, hist_G, hist_B, hist_x,
            hist_y, edges_RGB, edges_xy.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted yet.")

        return {
            "hist_R": self.histograms["R"],
            "hist_G": self.histograms["G"],
            "hist_B": self.histograms["B"],
            "hist_x": self.histograms["x"],
            "hist_y": self.histograms["y"],
            "edges_RGB": self.edges["R"],
            "edges_xy": self.edges["x"],
        }

    @classmethod
    def from_dict(
        cls, data: Dict[str, np.ndarray]
    ) -> "HistogramModel":
        """Reconstruct from a serialised dictionary.

        Args:
            data: Dictionary as returned by ``to_dict()``.

        Returns:
            Reconstructed HistogramModel instance.
        """
        model = cls()
        model.histograms = {
            "R": data["hist_R"],
            "G": data["hist_G"],
            "B": data["hist_B"],
            "x": data["hist_x"],
            "y": data["hist_y"],
        }
        model.edges = {
            "R": data["edges_RGB"],
            "G": data["edges_RGB"],
            "B": data["edges_RGB"],
            "x": data["edges_xy"],
            "y": data["edges_xy"],
        }
        model._fitted = True  # pylint: disable=W0212
        return model


def _dim_config(
    dim: int,
    bins_color: int = 32,
    bins_spatial: int = 3,
) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """Return dimension names and bin counts.

    Args:
        dim: Number of feature dimensions (3 or 5).
        bins_color: Bins per color channel.
        bins_spatial: Bins per spatial coordinate.

    Returns:
        Tuple of (names, bins) matching the dimension count.

    Raises:
        ValueError: If dim is not 3 or 5.
    """
    if dim == 5:
        return (
            ("R", "G", "B", "x", "y"),
            (bins_color, bins_color, bins_color,
             bins_spatial, bins_spatial),
        )
    if dim == 3:
        return (
            ("R", "G", "B"),
            (bins_color, bins_color, bins_color),
        )
    raise ValueError(
        f"Expected dim 3 or 5, got {dim}"
    )
