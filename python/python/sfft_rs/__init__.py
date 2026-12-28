"""Image subtraction with SFFT, on CPUs or NVIDIA GPUs.

    import sfft_rs

    science = sfft_rs.Exposure(image, variance, psf, sky_sigma, sources, header)
    difference = sfft_rs.subtract(science, reference)
    difference.image, difference.variance

A GPU is used if there is one. ``sfft_rs.set_device("cpu")`` or ``"gpu"``
changes that for every call, and ``subtract(..., device="gpu:1")`` for one.
"""

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_library = Path(__file__).with_name("libsfft_cuda.so")
if _library.exists():
    os.environ.setdefault("SFFT_CUDA_LIBRARY", str(_library))

from ._native import Difference, Gpu, device_count
from ._native import subtract as _subtract

__all__ = ["Difference", "Exposure", "device_count", "get_device", "set_device", "subtract"]

_device = None
_gpus = threading.local()


def _parse(device):
    """The number of a GPU, or None for the CPU."""
    kind, _, number = device.lower().partition(":")
    if kind == "cpu" and not number:
        return None
    if kind == "gpu" and (number.isdecimal() or not number):
        return int(number or 0)
    raise ValueError(f"unknown device {device!r}: choose 'cpu', 'gpu' or 'gpu:1'")


def set_device(device):
    """Choose ``'cpu'``, ``'gpu'`` or ``'gpu:1'`` for all calls; None detects a GPU."""
    global _device
    if device is not None:
        _parse(device)
    _device = device


def get_device():
    """The device that calls use unless they name one."""
    return _device or ("gpu" if device_count() > 0 else "cpu")


def _gpu(number):
    # One for each thread, so that threads can keep a GPU busy together.
    gpus = _gpus.__dict__.setdefault("open", {})
    if number not in gpus:
        gpus[number] = Gpu(number)
    return gpus[number]


@dataclass
class Exposure:
    """One image of a pair, on its own pixels."""

    #: Without its background, and NaN where a pixel has no value.
    image: np.ndarray
    variance: np.ndarray
    #: An odd number of pixels a side, with the source at the centre.
    psf: np.ndarray
    #: The noise of a pixel of blank sky.
    sky_sigma: float
    #: True on sources; the fit uses the pixels where both images have one. Leave
    #: out saturated stars with their wings, and any transient.
    sources: np.ndarray
    #: A FITS header with the sky coordinates, as text or from astropy. Not
    #: needed when both images have the same pixels.
    header: Any = None

    def _native(self):
        header = self.header
        if header is not None and not isinstance(header, str):
            header = header.tostring()
        return Exposure(
            np.asarray(self.image, np.float32),
            np.asarray(self.variance, np.float32),
            np.asarray(self.psf, np.float64),
            float(self.sky_sigma),
            np.asarray(self.sources, bool),
            header,
        )


def subtract(
    science,
    reference,
    *,
    half_width=1,
    kernel_degree=2,
    scale_degree=0,
    background_degree=None,
    interpolation="bilinear",
    device=None,
):
    """Subtract a reference from a science image.

    The reference is aligned with the science image, each image is convolved
    with the other's PSF, a kernel of ``2 * half_width + 1`` pixels a side is
    fitted to what still differs, and the noise is decorrelated. The kernel, the
    flux scale and the background difference vary over the image as polynomials
    of the degrees given; no background is fitted by default.
    """
    if interpolation not in ("bilinear", "lanczos"):
        raise ValueError(f"unknown interpolation {interpolation!r}: choose 'bilinear' or 'lanczos'")
    number = _parse(device or get_device())
    return _subtract(
        science._native(),
        reference._native(),
        half_width,
        kernel_degree,
        scale_degree,
        background_degree,
        interpolation == "lanczos",
        None if number is None else _gpu(number),
    )
