# [MODULO: modules/capture/__init__.py | v1.1]
"""Capture module — SAM-based image acquisition.

Qt-dependent classes are imported lazily so that
``MaskSaver`` remains usable in headless test
environments without PyQt5 installed.
"""

from modules.capture.mask_saver import MaskSaver

__all__ = [
    "CaptureApp",
    "ImageCanvas",
    "CameraService",
    "SAMService",
    "SAMWorker",
    "MaskSaver",
]


def __getattr__(name: str):
    """Lazy import for Qt-dependent symbols."""
    if name == "CaptureApp":
        from modules.capture.app import CaptureApp
        return CaptureApp
    if name == "ImageCanvas":
        from modules.capture.image_canvas import (
            ImageCanvas,
        )
        return ImageCanvas
    if name == "CameraService":
        from modules.capture.camera_service import (
            CameraService,
        )
        return CameraService
    if name in ("SAMService", "SAMWorker"):
        from modules.capture import sam_service
        return getattr(sam_service, name)
    raise AttributeError(
        f"module 'modules.capture' has no "
        f"attribute {name!r}"
    )
