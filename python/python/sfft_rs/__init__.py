"""Image subtraction with SFFT, on CPUs or NVIDIA GPUs.

    import sfft_rs

    sources = sfft_rs.find_sources(image, sky_sigma, psf, saturation=60000)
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
from ._native import find_sources as _find_sources
from ._native import subtract as _subtract

__all__ = [
    "Difference",
    "Exposure",
    "device_count",
    "find_sources",
    "get_device",
    "set_device",
    "subtract",
]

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
    #: out saturated stars with their wings, as ``find_sources`` does.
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


def find_sources(image, sky_sigma, psf, *, threshold=5.0, saturation=None, exclude=()):
    """The pixels that the sources of an image cover, for ``Exposure``.

    The image has no background, and NaN where a pixel has no value. Its sources
    are found where, smoothed to the width of the PSF, it is ``threshold`` times
    as bright as the noise. Those with a pixel of at least ``saturation`` are left
    out, as are those whose brightest pixels are missing and those at the positions
    in ``exclude``: rows of ``(y, x)``, zero at the centre of the first pixel. A
    source that touches one of these is kept.
    """
    exclude = np.asarray(exclude, np.float64).reshape(-1, 2)
    return _find_sources(
        np.asarray(image, np.float32),
        float(sky_sigma),
        np.asarray(psf, np.float64),
        threshold,
        saturation,
        exclude[np.isfinite(exclude).all(axis=1)].tolist(),
    )


def subtract(
    science,
    reference,
    *,
    half_width=1,
    kernel_degree=2,
    scale_degree=0,
    background_degree=None,
    interpolation="lanczos",
    change_sigma=5.0,
    change_share=0.05,
    device=None,
):
    """Subtract a reference from a science image.

    The reference is aligned with the science image, each image is convolved
    with the other's PSF, a kernel of ``2 * half_width + 1`` pixels a side is
    fitted to what still differs, and the noise is decorrelated. The kernel, the
    flux scale and the background difference vary over the image as polynomials
    of the degrees given; no background is fitted by default.

    The fit is then repeated without what changed between the images, so that a
    transient on a galaxy keeps its light: pixels where the difference is more
    than ``change_sigma`` times the noise and ``change_share`` of the light there.
    With ``change_sigma=None`` there is one fit, to all pixels.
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
        None if change_sigma is None else (change_sigma, change_share),
        None if number is None else _gpu(number),
    )
