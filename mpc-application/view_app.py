# [MODULO: view_app.py | v1.1]
# CAMBIO v1.0 → v1.1:
# - Python 3.9: Union[] en vez de |
"""View application for visualizing trained distributions.

Usage:
    python view_app.py --model model.npz --dims R G
    python view_app.py --model model.npz --all-pairs
    python view_app.py --model model.npz --dims R G B --save out.png
"""

import sys
from itertools import combinations
from typing import Union

import matplotlib.pyplot as plt

from modules.view.data.model_loader import (
    load_model,
    parse_args,
    parse_dims,
)
from modules.view.models import GMMViewer, HistogramViewer

ViewerType = Union[GMMViewer, HistogramViewer]


def create_viewer(
    model_type: str,
    params: dict,
) -> ViewerType:
    """Create appropriate viewer based on model type.

    Args:
        model_type: 'gmm' or 'histogram'.
        params: Model parameters dictionary.

    Returns:
        Viewer instance.

    Raises:
        ValueError: If model type is unknown.
    """
    if model_type == "gmm":
        return GMMViewer(params)
    if model_type == "histogram":
        return HistogramViewer(params)
    raise ValueError(f"Unknown model type: {model_type}")


def plot_all_pairs(viewer: ViewerType) -> plt.Figure:
    """Plot all 2D dimension pairs.

    Args:
        viewer: Model viewer instance.

    Returns:
        Figure with all pairs.
    """
    info = viewer.get_model_info()
    n_dims = info.get("dimensions", 5)
    dimensions = list(range(n_dims))
    pairs = list(combinations(dimensions, 2))
    n_pairs = len(pairs)

    n_cols = 3
    n_rows = (n_pairs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
    )
    axes_flat = axes.flatten() if n_pairs > 1 else [axes]

    for idx, (d_1, d_2) in enumerate(pairs):
        viewer.plot_marginal((d_1, d_2), ax=axes_flat[idx])

    for idx in range(n_pairs, len(axes_flat)):
        axes_flat[idx].axis("off")

    viewer_name = type(viewer).__name__
    fig.suptitle(f"All 2D Marginal Pairs - {viewer_name}")
    fig.tight_layout()
    return fig


def main() -> int:
    """Main entry point for view application.

    Returns:
        Exit code.
    """
    args = parse_args()

    try:
        model_type, obj_params, bg_params = load_model(
            args.model
        )

        if args.type != "auto":
            model_type = args.type

        class_params = obj_params
        class_name = "object"

        if args.class_type in ("background", "bg"):
            class_params = bg_params
            class_name = "background"

        print(
            f"Loading {model_type} model "
            f"for {class_name}..."
        )
        viewer = create_viewer(model_type, class_params)

        info = viewer.get_model_info()
        print(f"Model info: {info}")
        n_dims = info.get("dimensions", 5)

        if args.all_pairs:
            fig = plot_all_pairs(viewer)
        else:
            # If model is 3D and we have default ["R", "G"], map to [0, 1]
            if n_dims == 3 and args.dims == ["R", "G"]:
                dim_indices = [0, 1]
                dim_names = ["Proj 0", "Proj 1"]
            else:
                dim_indices = parse_dims(args.dims)
                dim_names = args.dims

            if len(dim_indices) == 1:
                dim_indices = [
                    dim_indices[0], dim_indices[0],
                ]
            print(
                f"Plotting dimensions: {dim_names} "
                f"-> indices {dim_indices}"
            )
            fig = viewer.plot_marginal(
                tuple(dim_indices)
            )

        if args.save:
            fig.savefig(
                args.save, dpi=150, bbox_inches="tight",
            )
            print(f"Saved to {args.save}")

        if args.interactive:
            plt.show()

        return 0

    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
