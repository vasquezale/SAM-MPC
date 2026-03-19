# [MODULO: modules/view/data/model_loader.py | v1.1]
# CAMBIO v1.0 → v1.1:
# - Usa model_serializer.load_model() en vez de leer claves
#   directas (mu_obj, L_obj) que no existen en nuestro format
# - Python 3.9: Dict, Tuple, List en vez de dict, tuple, list
"""Model loader for view application.

Loads trained models from .npz files using the shared
model_serializer to ensure contract compliance.
"""

import argparse
from typing import Any, Dict, List, Tuple

from modules.train.model_serializer import load_model as _load


def load_model(
    path: str,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Load a trained model from .npz file.

    Uses model_serializer.load_model() which validates
    the model against shared/contracts.py.

    Args:
        path: Path to the .npz model file.

    Returns:
        Tuple of (model_type, params_object,
        params_background).

    Raises:
        FileNotFoundError: If file does not exist.
        AssertionError: If model fails contract validation.
    """
    model = _load(path)
    model_type = str(model["model_type"])

    if model_type == "gmm":
        obj_params = model["gmm_objeto"]
        bg_params = model["gmm_fondo"]
    else:
        obj_params = model["histogram_objeto"]
        bg_params = model["histogram_fondo"]

    return model_type, obj_params, bg_params


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "View trained model marginal distributions"
        ),
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained model (.npz)",
    )
    parser.add_argument(
        "--type", type=str,
        choices=["gmm", "histogram", "auto"],
        default="auto",
        help="Model type (auto-detect if not specified)",
    )
    parser.add_argument(
        "--class", dest="class_type", type=str,
        choices=["object", "background", "bg"],
        default="object",
        help="Which class to visualize",
    )
    parser.add_argument(
        "--dims", type=str, nargs="+",
        default=["R", "G"],
        help="Dimensions to visualize (e.g., R G B)",
    )
    parser.add_argument(
        "--all-pairs", action="store_true",
        help="Show all 2D dimension pairs",
    )
    parser.add_argument(
        "--save", type=str,
        help="Save figure to file",
    )
    parser.add_argument(
        "--interactive", action="store_true",
        default=True,
        help="Show interactive plot (default: True)",
    )
    return parser.parse_args()


DIMENSION_MAP = {
    "R": 0, "G": 1, "B": 2, "x": 3, "y": 4,
    "PROJ 0": 0, "PROJ 1": 1, "PROJ 2": 2,
    "P0": 0, "P1": 1, "P2": 2,
}


def parse_dims(dims: List[str]) -> List[int]:
    """Parse dimension strings to indices.

    Args:
        dims: List of dimension strings
            (e.g., ['R', 'G', 'B', 'P0', 'Proj 1']).

    Returns:
        List of dimension indices.

    Raises:
        ValueError: If a dimension name is unknown.
    """
    result = []
    for dim_str in dims:
        # Check if it's a direct digit
        if dim_str.isdigit():
            result.append(int(dim_str))
            continue

        key = dim_str.upper()
        if key in DIMENSION_MAP:
            result.append(DIMENSION_MAP[key])
        elif dim_str.lower() in DIMENSION_MAP:
            result.append(
                DIMENSION_MAP[dim_str.lower()]
            )
        else:
            raise ValueError(
                f"Unknown dimension: {dim_str}"
            )
    return result
