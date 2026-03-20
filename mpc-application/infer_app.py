#!/usr/bin/env python3
"""Inference application for real-time object detection.

This application performs real-time inference using trained GMM models
with support for Bayesian refinement.

Usage:
    python infer_app.py --model models/model.npz --camera 0
    python infer_app.py --model models/model.npz --iterations 5 --kernel-size 7

Requirements:
    FR-11: Real-time video capture (>=10 fps)
    FR-12: Simultaneous display (camera + probability map)
    FR-13: Grayscale probability encoding (black=0, white=1)
    FR-14: Iterative Bayesian refinement
    FR-15: Command-line argument selection
"""

import argparse
import sys
import time

import cv2
import numpy as np

from modules.infer.engines.gmm_inference import GMMInference
from modules.infer.engines.histogram_inference import (HistogramInference,)
from modules.infer.capture.camera_capture import CameraCapture
from modules.infer.refinement.bayesian_refiner import BayesianRefiner
from modules.infer.visualization.dual_view import DualVisualizer
from shared.projection import build_projection_matrix


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Real-time inference for object detection"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model (.npz)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--no-project",
        dest="use_projection",
        action="store_false",
        default=True,
        help="Disable projection matrix (use 5D features)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Bayesian refinement iterations (default: 0)",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=5,
        help="Gaussian kernel size for refinement (default: 5)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Gaussian sigma for refinement (default: 1.0)",
    )
    parser.add_argument(
        "--fps-limit",
        type=int,
        default=0,
        help="Limit FPS (0 = no limit, default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Camera frame width (default: 640)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Camera frame height (default: 480)",
    )
    return parser.parse_args()


def main() -> int:
    """Main entry point for inference application.

    Returns:
        Exit code.
    """
    args = parse_args()

    print("Initializing inference...")
    print(f"  Model: {args.model}")
    print(f"  Camera: {args.camera}")
    print(f"  Projection: {args.use_projection}")
    print(f"  Refinement iterations: {args.iterations}")
    print(f"  Kernel size: {args.kernel_size}")
    print(f"  Sigma: {args.sigma}")

    projection = None
    if args.use_projection:
        projection = build_projection_matrix()

    try:
        model_dict = np.load(
            args.model, allow_pickle=True
        )
        model_type = str(
            model_dict.get("model_type", "unknown")
        )

        if model_type == "gmm":
            inference = GMMInference(
                args.model, projection
            )
        elif model_type == "histogram":
            inference = HistogramInference(args.model)
        else:
            print(
                f"Error: unknown model type '{model_type}'",
                file=sys.stderr,
            )
            return 1

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    refiner = BayesianRefiner(
        kernel_size=args.kernel_size,
        sigma=args.sigma,
    )

    camera = CameraCapture(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
    )

    visualizer = DualVisualizer()

    print("\nStarting inference loop...")
    print("Press 'q' or ESC to quit")

    fps_window = []
    frame_time = 1.0 / max(args.fps_limit, 1)

    try:
        while True:
            loop_start = time.perf_counter()

            ret, frame = camera.read()
            if not ret:
                print("Warning: Failed to read frame")
                continue

            prob_map = inference.predict(frame)

            for _ in range(args.iterations):
                inference.set_prior(refiner.smooth(prob_map))
                prob_map = inference.predict(frame)
            if args.iterations > 0:
                inference.clear_prior()

            if args.fps_limit > 0:
                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_time - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            current_fps = camera.get_fps()
            fps_window.append(current_fps)
            if len(fps_window) > 30:
                fps_window.pop(0)
            avg_fps = (
                sum(fps_window) / len(fps_window)
                if fps_window else 0
            )

            display_frame = frame.copy()
            cv2.putText(
                display_frame,
                f"FPS: {avg_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display_frame,
                f"Refine Iters: {args.iterations} (+/-)",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display_frame,
                f"Sigma: {args.sigma:.1f} ([/])",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            key = visualizer.show(display_frame, prob_map)

            # --- Dynamic parameter control (FR-15) ---
            if key == ord("+") or key == ord("="):
                args.iterations += 1
            elif key == ord("-") or key == ord("_"):
                args.iterations = max(0, args.iterations - 1)
            elif key == ord("]"):
                args.sigma += 0.1
                refiner.sigma = args.sigma
                refiner._build_kernel()
            elif key == ord("["):
                args.sigma = max(0.1, args.sigma - 0.1)
                refiner.sigma = args.sigma
                refiner._build_kernel()
            elif key == ord("q") or key == 27:
                break
            # -----------------------------------------

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        visualizer.release()
        camera.release()
        cv2.destroyAllWindows()

    print("Inference stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
