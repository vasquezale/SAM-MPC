# [MODULO: train_app.py | FUNCIÓN: main | v1.0]
"""Entry point for the train module.

Orchestrates: load images/masks -> validate -> extract
features -> balance classes -> (optional) project with A
-> fit model -> validate -> serialize to model.npz.

Usage:
    python train_app.py --type gmm --k 4 --lambda 0.01
    python train_app.py --type histogram
    python train_app.py --type gmm --no-project --k 6
"""

import argparse
import glob
import os
import time
from typing import List, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt

from modules.train.feature_extractor import (
    extract_features,
    balance_classes,
)
from modules.train.gmm import GMMModel
from modules.train.histogram import HistogramModel
from modules.train.model_serializer import save_model
from shared.contracts import validate_image, validate_mask
from shared.projection import build_projection_matrix


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train GMM or histogram model."
    )
    parser.add_argument(
        "--data", default="./data",
        help="Root data directory (default: ./data)",
    )
    parser.add_argument(
        "--model", default="./models/model.npz",
        help="Output model path",
    )
    parser.add_argument(
        "--type", choices=("gmm", "histogram"),
        default="gmm",
        help="Model type (default: gmm)",
    )
    parser.add_argument(
        "--k", type=int, default=4,
        help="GMM components (default: 4)",
    )
    parser.add_argument(
        "--lambda", dest="lambda_reg", type=float,
        default=0.01,
        help="Regularisation weight (default: 0.01)",
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--iter", dest="n_iter", type=int,
        default=100,
        help="GD iterations (default: 100)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--no-project", dest="project",
        action="store_false", default=True,
        help="Skip projection A (use z in R^5)",
    )
    parser.add_argument(
        "--bins-color", dest="bins_color",
        type=int, default=32,
        help="Histogram bins per color channel R,G,B (default: 32)",
    )
    parser.add_argument(
        "--bins-spatial", dest="bins_spatial",
        type=int, default=3,
        help="Histogram bins per spatial coord x,y (default: 3)",
    )
    parser.add_argument(
        "--plot-history",
        type=str,
        default="models/training_diagnostic.png",
        help="Path to save training cost history plot.",
    )
    parser.add_argument(
        "--delta-min", dest="delta_min",
        type=float, default=0.1,
        help="NFR-3: min pairwise mean separation (default: 0.1)",
    )
    return parser.parse_args()

# Pipeline del modulo train

# 1. Cargar imágenes y máscaras, validando su formato.
def load_pairs(
    data_dir: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load and validate image-mask pairs from disk.

    Args:
        data_dir: Root directory with images/ and masks/.

    Returns:
        Tuple of (images, masks) lists.

    Raises:
        FileNotFoundError: If no images found.
        ValueError: If a mask is missing.
    """
    img_dir = os.path.join(data_dir, "images")
    mask_dir = os.path.join(data_dir, "masks")
    pattern = os.path.join(img_dir, "img_*.png")
    img_paths = sorted(glob.glob(pattern))

    if not img_paths:
        raise FileNotFoundError(
            f"No images matching {pattern}"
        )

    images: List[np.ndarray] = []
    masks: List[np.ndarray] = []

    for img_path in img_paths:
        basename = os.path.basename(img_path)
        mask_path = os.path.join(mask_dir, basename)

        if not os.path.isfile(mask_path):
            raise ValueError(
                f"Missing mask for {basename}"
            )

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        validate_image(img)

        mask = cv2.imread(
            mask_path, cv2.IMREAD_GRAYSCALE
        )
        validate_mask(mask)

        images.append(img)
        masks.append(mask)

    return images, masks


def main() -> None:
    """Run the full training pipeline."""
    args = parse_args()

    print(f"Loading data from {args.data}...")
    images, masks = load_pairs(args.data)
    print(f"  {len(images)} image-mask pairs loaded.")

    print("Extracting features z=[R,G,B,x,y]...")
    t_0 = time.perf_counter()
    pix_obj, pix_bg = extract_features(images, masks)
    t_feat = time.perf_counter() - t_0
    print(
        f"  Object: {pix_obj.shape[0]:,} px  "
        f"Background: {pix_bg.shape[0]:,} px  "
        f"({t_feat:.3f}s)"
    )

    print("Balancing classes...")
    pix_obj, pix_bg = balance_classes(
        pix_obj, pix_bg, seed=args.seed,
    )
    print(f"  Balanced: {pix_obj.shape[0]:,} per class.")

    mat_a = build_projection_matrix()

    if args.type == "gmm":
        if args.project:
            print("Projecting with A (R^5 -> R^3)...")
            pix_obj_t = (mat_a @ pix_obj.T).T
            pix_bg_t = (mat_a @ pix_bg.T).T
            dim = 3
        else:
            print("No projection (R^5).")
            pix_obj_t = pix_obj
            pix_bg_t = pix_bg
            dim = 5
        h_obj, h_bg = _train_gmm(
            args, pix_obj_t, pix_bg_t, dim, mat_a,
        )
        if args.plot_history:
            _plot_training_history(
                h_obj, h_bg, args.plot_history
            )
    else:
        # Histograms always use full 5-D features
        # (contract requires hist_x and hist_y)
        print("Histogram: using full 5-D features.")
        _train_histogram(
            args, pix_obj, pix_bg, mat_a,
        )

    print("Done.")


def _train_gmm(
    args: argparse.Namespace,
    pix_obj: np.ndarray,
    pix_bg: np.ndarray,
    dim: int,
    mat_a: np.ndarray,
) -> Tuple[List[float], List[float]]:
    """Train and save GMM models."""
    print(
        f"Training GMM (K={args.k}, "
        f"lambda={args.lambda_reg}, "
        f"lr={args.lr}, iter={args.n_iter})..."
    )
    m_obj = GMMModel(k=args.k, dim=dim)
    m_bg = GMMModel(k=args.k, dim=dim)

    t_0 = time.perf_counter()
    h_obj = m_obj.fit(
        pix_obj, lambda_reg=args.lambda_reg,
        lr=args.lr, n_iter=args.n_iter,
        seed=args.seed, use_autograd=False,
        delta_min=args.delta_min,
    )
    h_bg = m_bg.fit(
        pix_bg, lambda_reg=args.lambda_reg,
        lr=args.lr, n_iter=args.n_iter,
        seed=args.seed + 1, use_autograd=False,
        delta_min=args.delta_min,
    )
    t_train = time.perf_counter() - t_0

    print(f"  Obj J: {h_obj[0]:.2f} -> {h_obj[-1]:.2f}")
    print(f"  BG  J: {h_bg[0]:.2f} -> {h_bg[-1]:.2f}")
    print(f"  Time: {t_train:.3f}s")

    save_model(
        args.model, "gmm", mat_a,
        m_obj.to_dict(), m_bg.to_dict(),
    )
    print(f"Model saved to {args.model}")

    _save_homography_to_data(args.data, mat_a)

    return h_obj, h_bg


def _plot_training_history(
    h_obj: List[float],
    h_bg: List[float],
    path: str,
) -> None:
    """Plot GMM training cost history."""
    plt.figure(figsize=(10, 6))
    plt.plot(h_obj, label="Object Cost (J)", color="blue")
    plt.plot(h_bg, label="Background Cost (J)", color="red")
    plt.xlabel("Iteration")
    plt.ylabel("Cost J (NLL + Regularization)")
    plt.title("GMM Training Convergence")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Training history plot saved to {path}")


def _train_histogram(
    args: argparse.Namespace,
    pix_obj: np.ndarray,
    pix_bg: np.ndarray,
    mat_a: np.ndarray,
) -> None:
    """Train and save histogram models."""
    print(
        f"Training histograms "
        f"(bins_color={args.bins_color}, "
        f"bins_spatial={args.bins_spatial})..."
    )
    m_obj = HistogramModel(
        bins_color=args.bins_color,
        bins_spatial=args.bins_spatial,
    )
    m_bg = HistogramModel(
        bins_color=args.bins_color,
        bins_spatial=args.bins_spatial,
    )

    t_0 = time.perf_counter()
    m_obj.fit(pix_obj)
    m_bg.fit(pix_bg)
    t_train = time.perf_counter() - t_0
    print(f"  Time: {t_train:.3f}s")

    save_model(
        args.model, "histogram", mat_a,
        m_obj.to_dict(), m_bg.to_dict(),
    )
    print(f"Model saved to {args.model}")

    _save_homography_to_data(args.data, mat_a)


def _save_homography_to_data(data_dir: str, mat_a: np.ndarray) -> None:
    """Save homography matrix A to data directory."""
    homography_path = os.path.join(data_dir, "homography.npz")
    np.savez(homography_path, A=mat_a)
    print(f"Homography matrix saved to {homography_path}")


if __name__ == "__main__":
    main()
