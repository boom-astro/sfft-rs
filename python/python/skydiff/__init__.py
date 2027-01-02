"""Image subtraction with SFFT or ZOGY, on CPUs or NVIDIA GPUs.

    import skydiff

    sources = skydiff.find_sources(image, sky_sigma, psf, saturation=60000)
    science = skydiff.Exposure(image, variance, psf, sky_sigma, sources, header)
    difference = skydiff.subtract(science, reference)
    difference.image, difference.variance

A GPU is used if there is one. ``skydiff.set_device("cpu")`` or ``"gpu"``
changes that for every call, and ``subtract(..., device="gpu:1")`` for one.
"""

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

_library = Path(__file__).with_name("libsfft_cuda.so")
if _library.exists():
    os.environ.setdefault("SFFT_CUDA_LIBRARY", str(_library))

from ._native import Difference, Gpu, ZogyDifference, device_count
from ._native import Mosaic as _Mosaic
from ._native import Stack as _Stack
from ._native import check_transients as _check_transients
from ._native import find_cosmic_rays as _find_cosmic_rays
from ._native import find_sources as _find_sources
from ._native import subtract as _subtract
from ._native import subtract_zogy as _subtract_zogy
from .errors import FitError, GpuError, InputError, SkydiffError

__all__ = [
    "Calibration",
    "Difference",
    "Exposure",
    "FitError",
    "GpuError",
    "InputError",
    "Layer",
    "SkydiffError",
    "Stack",
    "ZogyDifference",
    "check_transients",
    "device_count",
    "find_cosmic_rays",
    "find_sources",
    "find_transients",
    "get_device",
    "mosaic",
    "set_device",
    "subtract",
    "subtract_zogy",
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


def _text(header):
    return header if header is None or isinstance(header, str) else header.tostring()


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
        return Exposure(
            np.asarray(self.image, np.float32),
            np.asarray(self.variance, np.float32),
            np.asarray(self.psf, np.float64),
            float(self.sky_sigma),
            np.asarray(self.sources, bool),
            _text(self.header),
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


def find_cosmic_rays(image, variance, psf):
    """The pixels of an image, before any convolution, that cosmic rays hit.

    They stand out more from the pixels beside them than light that went through
    the PSF can. With stars less than about two pixels wide, only the strongest are
    told from stars.
    """
    return _find_cosmic_rays(
        np.asarray(image, np.float32), np.asarray(variance, np.float32), np.asarray(psf, np.float64)
    )


def mosaic(tiles, header, shape, *, smoothing=0.7):
    """Images with finer pixels as one on the pixels of ``header`` and ``shape``.

    This makes a reference from the images of another telescope, such as the tiles of a
    survey. Each tile is ``(image, variance, header)``, with NaN where a pixel has no
    value. They are taken one at a time, so that a generator can read them from files.

    Read at the centres of coarse pixels, sharp stars lose the light between them. Here
    each pixel has the mean around its centre, weighted with a Gaussian ``smoothing``
    pixels wide (one standard deviation), times its area, so that sources keep their
    flux. Where tiles overlap, a pixel comes from the one that misses the least of its
    light.

    Returns the image and its variance, NaN where no tile has a value. The variance is
    that of the light of a star, whose pixels share their noise: single pixels scatter
    less. Measure the PSF on the image; the square root of the median variance serves as
    ``sky_sigma``.
    """
    whole = _Mosaic(_text(header), tuple(shape), smoothing)
    for image, variance, own in tiles:
        whole.add(np.asarray(image, np.float32), np.asarray(variance, np.float32), _text(own))
    return tuple(whole.images())


def _is_lanczos(interpolation):
    if interpolation not in ("bilinear", "lanczos"):
        raise ValueError(f"unknown interpolation {interpolation!r}: choose 'bilinear' or 'lanczos'")
    return interpolation == "lanczos"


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
    lanczos = _is_lanczos(interpolation)
    number = _parse(device or get_device())
    return _subtract(
        science._native(),
        reference._native(),
        half_width,
        kernel_degree,
        scale_degree,
        background_degree,
        lanczos,
        None if change_sigma is None else (change_sigma, change_share),
        None if number is None else _gpu(number),
    )


class Calibration(NamedTuple):
    """How a reference compares with a science image on the same pixels."""

    #: Science counts per reference count.
    scale: float
    #: The sky of the science image above that of the scaled reference.
    background: float = 0.0
    #: ``(y, x)`` in the aligned reference of a source, from where the science image has it.
    shift: tuple = (0.0, 0.0)


def subtract_zogy(
    science,
    reference,
    *,
    calibration=None,
    position_error=0.03,
    part=512,
    psfs=(None, None),
    interpolation="lanczos",
    device=None,
):
    """Subtract a reference from a science image with ZOGY, on a GPU if available or on CPU.

    This is the method of Zackay, Ofek & Gal-Yam (2016). It takes the PSFs as they
    are given instead of fitting a kernel: when they are 5% too wide, bright sources
    keep about 5% of their light.

    The flux scale, the background and the shift between the images are fitted to
    the sources that both have, unless a ``Calibration`` gives them. The noise is
    that of the variances, not ``sky_sigma``. ``position_error`` is that of a star in
    each image, in pixels along each axis; it keeps the flanks of bright stars from
    being taken for transients in ``corrected_score``.

    Parts of the image about ``part`` pixels a side each get filters for their own
    noise and PSFs. For PSFs that vary, ``psfs`` holds an array for the science image
    and one for the reference, or None for the PSF of the ``Exposure``. An array has
    the shape ``(rows, columns, side, side)``, with a PSF for the centre of each of
    ``rows`` by ``columns`` equal parts of the image.
    """
    number = _parse(device or get_device())
    return _subtract_zogy(
        science._native(),
        reference._native(),
        calibration,
        position_error,
        part,
        [None if v is None else np.asarray(v, np.float64) for v in psfs],
        _is_lanczos(interpolation),
        None if number is None else _gpu(number),
    )


@dataclass
class Layer:
    """A difference in a ``Stack``."""

    difference: Difference | ZogyDifference
    #: The PSF of its science image.
    psf: np.ndarray
    #: The header of its science image. Not needed when all layers have the same pixels.
    header: Any = None
    #: What to multiply its fluxes with, so that those of all layers compare.
    scale: float = 1.0


@dataclass
class _Layer:
    image: np.ndarray
    variance: np.ndarray
    psf: np.ndarray
    scale: float
    shared: float
    header: Any


#: The columns that ``find_transients`` gives.
FOUND = np.dtype(
    [
        ("y", float),
        ("x", float),
        ("flux", float),
        ("error", float),
        ("misfit", float),
        ("like_a_star", bool),
    ]
)


class Stack:
    """The fluxes of point sources in several differences together.

    ``flux`` and ``error`` are those of a source at each pixel, and ``used`` is the
    number of layers they come from. The pixels are those of ``header``, with this
    ``shape``, or of the first layer. The layers are weighted by their depth. The
    error counts the noise of the reference, which must be the same for all layers
    and does not average out.

    With ``clip``, three layers or more are averaged without those that are this many
    times their error from the median, so that cosmic rays and asteroids drop out. A
    source may vary by half its flux. ``clip=None`` keeps all layers.
    """

    def __init__(self, layers, header=None, shape=None, clip=4.0):
        layers = list(layers)
        if not layers:
            raise InputError("a stack takes at least one layer")
        self._header = _text(layers[0].header if header is None else header)
        self._layers = []
        for layer in layers:
            psf, d = np.asarray(layer.psf, np.float64), layer.difference
            shared = d.reference_share(psf) if len(layers) > 1 else 0.0
            self._layers.append(
                _Layer(d.image, d.variance, d.psf(psf), layer.scale, shared, _text(layer.header))
            )
        shape = layers[0].difference.image.shape if shape is None else tuple(shape)
        self._stack = _Stack(self._layers, self._header, shape, clip)
        self.flux, self.error, self.used = self._stack.images()

    def find_transients(self, threshold=5.0):
        """The peaks and holes above ``threshold`` times their error, as an array.

        ``y`` and ``x`` are in the pixels of the stack, zero at the centre of the
        first one. ``misfit`` is the light that does not fit the PSF beyond doubt,
        within it or beside it, relative to the flux: near 0 for a star, and near 1
        for cosmic rays, the trails of satellites, dipoles and what is left of badly
        subtracted sources. ``like_a_star`` is true where it is below 0.3.
        """
        found = self._stack.find_transients(self._layers, self._header, threshold)
        return np.array(found, FOUND)


def find_transients(difference, psf, *, threshold=5.0):
    """``Stack.find_transients`` for one difference, whose science image has this PSF."""
    return Stack([Layer(difference, psf)]).find_transients(threshold)


#: The columns that ``check_transients`` gives.
DOUBTS = np.dtype([("hole", bool), ("cosmic_ray", bool)])


def check_transients(found, science, reference):
    """Look for what may have made each transient in the images of the pair.

    ``found`` is what ``find_transients`` gave for the difference of ``science`` and
    ``reference``. In the array returned, ``hole`` is true where the image that a
    source is missing from is negative, which leaves light where there is none, and
    ``cosmic_ray`` where one hit the image with the source. The convolutions of the
    subtraction give both the shape of a star.
    """
    found = np.asarray(found, FOUND)
    return np.array(
        _check_transients(found.tolist(), science._native(), reference._native()), DOUBTS
    )
