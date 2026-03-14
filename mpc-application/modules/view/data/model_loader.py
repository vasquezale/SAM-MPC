"""Model loader for view application.

Loads trained models from .npz files.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np


def load_model(path: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Load a trained model from .npz file.

    Args:
        path: Path to the .npz model file

    Returns:
        tuple: (model_type, params_object, params_background)

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If model format is invalid
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    data = np.load(path)

    model_type = str(data.get("model_type", "unknown"))
    if model_type == "unknown":
        raise ValueError("Invalid model file: missing 'model_type' key")

    if model_type == "histogram":
        obj_params = {
            "hist_R": data["hist_R_obj"],
            "hist_G": data["hist_G_obj"],
            "hist_B": data["hist_B_obj"],
            "hist_x": data["hist_x_obj"],
            "hist_y": data["hist_y_obj"],
            "edges_RGB": data["edges_RGB_obj"],
            "edges_xy": data["edges_xy_obj"],
        }
        bg_params = {
            "hist_R": data["hist_R_bg"],
            "hist_G": data["hist_G_bg"],
            "hist_B": data["hist_B_bg"],
            "hist_x": data["hist_x_bg"],
            "hist_y": data["hist_y_bg"],
            "edges_RGB": data["edges_RGB_bg"],
            "edges_xy": data["edges_xy_bg"],
        }
    else:
        obj_params = {
            "mu": data["mu_obj"],
            "L": data["L_obj"],
            "alpha": data["alpha_obj"],
        }

        bg_params = {
            "mu": data["mu_bg"],
            "L": data["L_bg"],
            "alpha": data["alpha_bg"],
        }

    return model_type, obj_params, bg_params


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="View trained model marginal distributions"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model (.npz)",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["gmm", "histogram", "auto"],
        default="auto",
        help="Model type (auto-detect if not specified)",
    )
    parser.add_argument(
        "--class",
        dest="class_type",
        type=str,
        choices=["object", "background", "bg"],
        default="object",
        help="Which class to visualize",
    )
    parser.add_argument(
        "--dims",
        type=str,
        nargs="+",
        default=["R", "G"],
        help="Dimensions to visualize (e.g., R G B, R G, x y)",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="Show all 2D dimension pairs",
    )
    parser.add_argument(
        "--save",
        type=str,
        help="Save figure to file",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        default=True,
        help="Show interactive plot (default: True)",
    )
    return parser.parse_args()


DIMENSION_MAP = {
    "R": 0,
    "G": 1,
    "B": 2,
    "x": 3,
    "y": 4,
}


def parse_dims(dims: list[str]) -> list[int]:
    """Parse dimension strings to indices.

    Args:
        dims: List of dimension strings (e.g., ['R', 'G', 'B'])

    Returns:
        List of dimension indices
    """
    result = []
    for d in dims:
        d_upper = d.upper()
        if d_upper in DIMENSION_MAP:
            result.append(DIMENSION_MAP[d_upper])
        elif d_lower := d.lower() if d[0].isalpha() else None:
            if d_lower in DIMENSION_MAP:
                result.append(DIMENSION_MAP[d_lower])
            else:
                raise ValueError(f"Unknown dimension: {d}")
        else:
            raise ValueError(f"Unknown dimension: {d}")
    return result
