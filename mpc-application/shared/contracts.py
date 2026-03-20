# [MODULO: shared/contracts.py | FUNCIÓN: contracts | v1.0]
"""Validation contracts for inter-module data integrity.

Every I/O boundary in the pipeline calls these validators:
  - capture calls validate_mask() before saving.
  - train calls validate_mask() after reading.
  - train calls validate_model() before serializing.
  - view and infer call validate_model() after loading.
"""

import numpy as np

_VALID_MASK_VALUES = np.array([0, 128, 255], dtype=np.uint8)


def validate_mask(mask: np.ndarray) -> None:
    """Validate a segmentation mask array.

    Args:
        mask: Single-channel uint8 array with values in
            {0, 128, 255}.

    Raises:
        AssertionError: If any contract is violated.
    """
    assert isinstance(mask, np.ndarray), (
        "Mask must be np.ndarray, "
        f"got {type(mask).__name__}"
    )
    assert mask.ndim == 2, (
        f"Mask must be 2-D (H, W), got ndim={mask.ndim} "
        f"shape={mask.shape}"
    )
    assert mask.dtype == np.uint8, (
        f"Mask dtype must be uint8, got {mask.dtype}"
    )
    unique = np.unique(mask)
    invalid = np.setdiff1d(unique, _VALID_MASK_VALUES)
    assert invalid.size == 0, (
        "Mask contains invalid values: "
        f"{invalid.tolist()}. Allowed: {{0, 128, 255}}"
    )


def validate_image(img: np.ndarray) -> None:
    """Validate an RGB image array.

    Args:
        img: 3-channel uint8 array of shape (H, W, 3).

    Raises:
        AssertionError: If any contract is violated.
    """
    assert isinstance(img, np.ndarray), (
        "Image must be np.ndarray, "
        f"got {type(img).__name__}"
    )
    assert img.ndim == 3, (
        f"Image must be 3-D (H, W, C), got ndim={img.ndim} "
        f"shape={img.shape}"
    )
    assert img.shape[2] == 3, (
        f"Image must have 3 channels, got {img.shape[2]}"
    )
    assert img.dtype == np.uint8, (
        f"Image dtype must be uint8, got {img.dtype}"
    )


def validate_model(model: dict) -> None:
    """Validate a serialized model dictionary.

    Args:
        model: Dictionary loaded from model.npz containing
            model_type, version, A, and class-conditional
            parameters for GMM or histogram.

    Raises:
        AssertionError: If any contract is violated.
    """
    assert isinstance(model, dict), (
        f"Model must be dict, got {type(model).__name__}"
    )

    # --- required top-level keys ---
    assert "model_type" in model, (
        "Model missing key 'model_type'"
    )
    mtype = str(model["model_type"])
    assert mtype in ("gmm", "histogram"), (
        f"model_type must be 'gmm' or 'histogram', "
        f"got '{mtype}'"
    )

    assert "version" in model, (
        "Model missing key 'version'"
    )
    assert str(model["version"]) == "1.0", (
        f"version must be '1.0', got '{model['version']}'"
    )

    assert "A" in model, "Model missing key 'A'"
    mat_a = model["A"]
    assert hasattr(mat_a, "shape"), (
        "A must be an array with a shape attribute"
    )
    assert mat_a.shape == (3, 5), (
        f"A must have shape (3, 5), got {mat_a.shape}"
    )

    # --- class-conditional parameters ---
    if mtype == "gmm":
        _validate_gmm_params(model)
    else:
        _validate_histogram_params(model)


def _validate_gmm_params(model: dict) -> None:
    """Check GMM-specific keys and shapes.

    Args:
        model: Model dictionary with model_type == 'gmm'.

    Raises:
        AssertionError: On missing keys or shape mismatch.
    """
    for label in ("gmm_objeto", "gmm_fondo"):
        assert label in model, (
            f"GMM model missing key '{label}'"
        )
        group = model[label]
        assert isinstance(group, dict), (
            f"'{label}' must be a dict, "
            f"got {type(group).__name__}"
        )
        for key in ("alpha", "mu", "L"):
            assert key in group, (
                f"'{label}' missing key '{key}'"
            )

        alpha = group["alpha"]
        mu_arr = group["mu"]
        chol_l = group["L"]

        assert alpha.ndim == 1, (
            f"'{label}.alpha' must be 1-D, "
            f"got ndim={alpha.ndim}"
        )
        k_comp = alpha.shape[0]

        assert mu_arr.ndim == 2, (
            f"'{label}.mu' must be 2-D (K, D), "
            f"got ndim={mu_arr.ndim}"
        )
        assert mu_arr.shape[0] == k_comp, (
            f"'{label}.mu' K mismatch: "
            f"alpha has K={k_comp}, "
            f"mu has K={mu_arr.shape[0]}"
        )
        dim = mu_arr.shape[1]

        assert chol_l.ndim == 3, (
            f"'{label}.L' must be 3-D (K, D, D), "
            f"got ndim={chol_l.ndim}"
        )
        assert chol_l.shape == (k_comp, dim, dim), (
            f"'{label}.L' shape mismatch: expected "
            f"({k_comp}, {dim}, {dim}), "
            f"got {chol_l.shape}"
        )


def _validate_histogram_params(model: dict) -> None:
    """Check histogram-specific keys and shapes.

    Args:
        model: Model dict with model_type == 'histogram'.

    Raises:
        AssertionError: On missing keys or shape mismatch.
    """
    for label in ("histogram_objeto", "histogram_fondo"):
        assert label in model, (
            f"Histogram model missing key '{label}'"
        )
        group = model[label]
        assert isinstance(group, dict), (
            f"'{label}' must be a dict, "
            f"got {type(group).__name__}"
        )

        for key in (
            "hist_R", "hist_G", "hist_B",
            "hist_x", "hist_y",
            "edges_RGB", "edges_xy",
        ):
            assert key in group, (
                f"'{label}' missing key '{key}'"
            )

        # Structural consistency: all color bins equal,
        # all spatial bins equal, edges = bins + 1.
        n_rgb = group["hist_R"].shape[0]
        assert n_rgb > 0, (
            f"'{label}.hist_R' must have at least 1 bin"
        )
        for ch in ("hist_G", "hist_B"):
            assert group[ch].shape == (n_rgb,), (
                f"'{label}.{ch}' shape {group[ch].shape} "
                f"must match hist_R shape ({n_rgb},)"
            )
        assert group["edges_RGB"].shape == (n_rgb + 1,), (
            f"'{label}.edges_RGB' shape "
            f"{group['edges_RGB'].shape} must be "
            f"({n_rgb + 1},)"
        )

        n_xy = group["hist_x"].shape[0]
        assert n_xy > 0, (
            f"'{label}.hist_x' must have at least 1 bin"
        )
        assert group["hist_y"].shape == (n_xy,), (
            f"'{label}.hist_y' shape {group['hist_y'].shape} "
            f"must match hist_x shape ({n_xy},)"
        )
        assert group["edges_xy"].shape == (n_xy + 1,), (
            f"'{label}.edges_xy' shape "
            f"{group['edges_xy'].shape} must be "
            f"({n_xy + 1},)"
        )
