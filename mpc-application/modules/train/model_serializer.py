# [MODULO: modules/train/model_serializer.py | v1.0]
"""Serialize and deserialize model.npz with atomic write.

Guarantees that every saved file passes validate_model()
before being committed to disk, and every loaded file is
validated immediately after reading.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np

from shared.contracts import validate_model


def save_model(
    path: str,
    model_type: str,
    mat_a: np.ndarray,
    model_obj_dict: Dict[str, Any],
    model_bg_dict: Dict[str, Any],
) -> None:
    """Save a trained model to disk with atomic write.

    Builds the full model dictionary, validates it against
    shared contracts, writes to a temporary file, then
    renames atomically.

    Args:
        path: Destination path (e.g. ``./models/model.npz``).
        model_type: Either ``'gmm'`` or ``'histogram'``.
        mat_a: Projection matrix A of shape (3, 5).
        model_obj_dict: Serialised parameters for the object
            class model, as returned by ``model.to_dict()``.
        model_bg_dict: Serialised parameters for the
            background class model.

    Raises:
        AssertionError: If the assembled model fails
            contract validation.
    """
    prefix_obj = f"{model_type}_objeto"
    prefix_bg = f"{model_type}_fondo"

    model: Dict[str, Any] = {
        "model_type": model_type,
        "version": "1.0",
        "A": mat_a,
        prefix_obj: model_obj_dict,
        prefix_bg: model_bg_dict,
    }

    validate_model(model)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")

    flat = _flatten_for_savez(model)
    np.savez(str(tmp), **flat)
    tmp.rename(out)


def load_model(path: str) -> Dict[str, Any]:
    """Load and validate a model from disk.

    Args:
        path: Path to the ``.npz`` file.

    Returns:
        Reconstructed model dictionary matching the
        structure expected by ``validate_model()``.

    Raises:
        FileNotFoundError: If *path* does not exist.
        AssertionError: If the loaded model fails
            contract validation.
    """
    raw = np.load(path, allow_pickle=True)
    model = _unflatten_from_npz(raw)
    validate_model(model)
    return model


# ------------------------------------------------------------------
# Helpers for npz flattening / unflattening
# ------------------------------------------------------------------

_SCALAR_KEYS = ("model_type", "version")
_GROUP_PREFIXES = (
    "gmm_objeto", "gmm_fondo",
    "histogram_objeto", "histogram_fondo",
)


def _flatten_for_savez(
    model: Dict[str, Any],
) -> Dict[str, Any]:
    """Flatten nested dicts into dot-separated keys.

    ``model["gmm_objeto"]["mu"]`` becomes
    ``"gmm_objeto.mu"`` in the flat dict.
    """
    flat: Dict[str, Any] = {}
    for key, val in model.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                flat[f"{key}.{sub_key}"] = sub_val
        elif key in _SCALAR_KEYS:
            flat[key] = np.array(str(val))
        else:
            flat[key] = val
    return flat


def _unflatten_from_npz(
    raw: np.lib.npyio.NpzFile,
) -> Dict[str, Any]:
    """Reconstruct nested dicts from dot-separated keys."""
    model: Dict[str, Any] = {}
    groups: Dict[str, Dict[str, Any]] = {}

    for key in raw.files:
        if "." in key:
            prefix, sub = key.split(".", 1)
            groups.setdefault(prefix, {})[sub] = raw[key]
        elif key in _SCALAR_KEYS:
            model[key] = str(raw[key])
        else:
            model[key] = raw[key]

    model.update(groups)
    return model
