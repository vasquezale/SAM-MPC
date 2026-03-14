#!/usr/bin/env python3
"""View application for visualizing trained model distributions.

This application loads a trained model (.npz) and visualizes
the marginal probability distributions in 2D or 3D projections.

Usage:
    python view_app.py --model model.npz --type gmm --class object --dims R G
    python view_app.py --model model.npz --type histogram --all-pairs
    python view_app.py --model model.npz --dims R G B --save output.png
"""

import sys
from itertools import combinations

import matplotlib.pyplot as plt

from modules.view.data.model_loader import (
    load_model,
    parse_args,
    parse_dims,
)
from modules.view.models import GMMViewer, HistogramViewer


def create_viewer(model_type: str, params: dict) -> GMMViewer | HistogramViewer:
    """Create appropriate viewer based on model type.

    Args:
        model_type: 'gmm' or 'histogram'
        params: Model parameters dictionary

    Returns:
        Viewer instance

    Raises:
        ValueError: If model type is unknown
    """
    if model_type == "gmm":
        return GMMViewer(params)
    elif model_type == "histogram":
        return HistogramViewer(params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def plot_all_pairs(viewer: GMMViewer | HistogramViewer) -> plt.Figure:
    """Plot all 2D dimension pairs.

    Args:
        viewer: Model viewer instance

    Returns:
        Figure with all pairs
    """
    dimensions = [0, 1, 2, 3, 4]
    dim_labels = ["R", "G", "B", "x", "y"]

    pairs = list(combinations(dimensions, 2))
    n_pairs = len(pairs)

    n_cols = 3
    n_rows = (n_pairs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_pairs > 1 else [axes]

    for idx, (d1, d2) in enumerate(pairs):
        viewer.plot_marginal((d1, d2), ax=axes[idx])

    for idx in range(n_pairs, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"All 2D Marginal Pairs - {type(viewer).__name__}")
    fig.tight_layout()
    return fig


def main() -> int:
    """Main entry point for view application.

    Returns:
        Exit code
    """
    args = parse_args()

    try:
        model_type, obj_params, bg_params = load_model(args.model)

        if args.type != "auto":
            model_type = args.type

        class_params = obj_params
        class_name = "object"

        if args.class_type in ("background", "bg"):
            class_params = bg_params
            class_name = "background"

        print(f"Loading {model_type} model for {class_name}...")
        viewer = create_viewer(model_type, class_params)

        info = viewer.get_model_info()
        print(f"Model info: {info}")

        if args.all_pairs:
            fig = plot_all_pairs(viewer)
        else:
            dim_indices = parse_dims(args.dims)

            if len(dim_indices) == 1:
                dim_indices = (dim_indices[0], dim_indices[0])

            print(f"Plotting dimensions: {args.dims} -> indices {dim_indices}")
            fig = viewer.plot_marginal(tuple(dim_indices))

        if args.save:
            fig.savefig(args.save, dpi=150, bbox_inches="tight")
            print(f"Saved to {args.save}")

        if args.interactive:
            plt.show()

        return 0

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
