"""The star shapes of JWST's imagers for forced-phot, from STPSF: jwst.py OUT [INSTRUMENT...]

OUT is a gzip file: a line of JSON for each detector and filter, with its name, the least
nodes per pixel, the pixels that they reach and their largest value, then an empty line,
then the nodes of all as 16-bit integers, the square roots of the nodes over the largest.
"""

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import convolve1d, spline_filter

# As in psf.rs: nodes per pixel, nodes beyond the reach, and pixels that a PSF reaches.
FINE, MARGIN, REACH = 3.0, 4, 12.0
SUB = 9
SHORT = "F070W F090W F115W F140M F150W F150W2 F162M F164N F182M F187N F200W F210M F212N"
LONG = (
    "F250M F277W F300M F322W2 F323N F335M F356W F360M F405N F410M F430M F444W F460M F466N "
    "F470N F480M"
)
MIRI = "F560W F770W F1000W F1130W F1280W F1500W F1800W F2100W F2550W"
NIRCAM = [(f"NRC{m}{i}", SHORT) for m in "AB" for i in "1234"] + [(f"NRC{m}5", LONG) for m in "AB"]
# What the files call them.
NAMES = {"NRCA5": "NRCALONG", "NRCB5": "NRCBLONG", "MIRIM": "MIRIMAGE"}
IMAGERS = {"NIRCAM": NIRCAM, "MIRI": [("MIRIM", MIRI)]}


def width(band, pixel):
    """The width of a star in pixels, as phot::jwst has it."""
    wave = int("".join(c for c in band[1:].split("W")[0] if c.isdigit())) / 100
    if band.startswith("F150W2") or band.startswith("F322W2"):
        wave = {"F150W2": 1.5, "F322W2": 3.2}[band]
    return 0.425 * np.hypot(1.03 * wave * 0.0317 / pixel, 0.5)


def shape(task):
    import stpsf

    instrument, detector, band = task
    camera = {"NIRCAM": stpsf.NIRCam, "MIRI": stpsf.MIRI}[instrument]()
    camera.filter = band
    camera.detector = detector
    camera.detector_position = (1024, 1024) if instrument == "NIRCAM" else (693, 512)
    scale = max(1.0, width(band, camera.pixelscale))
    reach, fine = int(np.ceil(REACH * scale)), int(np.ceil(FINE / scale))
    side = 2 * (reach + int(np.ceil(MARGIN / fine)) + 2) + 1
    psf = camera.calc_psf(oversample=SUB, fov_pixels=side, nlambda=15 if "2" in band[4:] else 9)
    fine_light = psf["OVERDIST"].data.astype(float)
    # A pixel's light, wherever its middle falls.
    box = np.ones(SUB)
    light = convolve1d(convolve1d(fine_light, box, 0, mode="constant"), box, 1, mode="constant")
    # Neighbouring pixels share some charge, which STPSF adds to whole pixels only.
    kernel, _ = stpsf.detectors.get_detector_ipc_model(camera.name, psf[0].header)
    kernels = kernel if isinstance(kernel, (list, tuple)) else [kernel]
    for k in kernels:
        k = np.asarray(getattr(k, "array", k), float)
        half = k.shape[0] // 2
        # Half of a detector is read from the other side.
        k = (k + k[::-1, ::-1]) / 2
        light = sum(
            k[y + half, x + half] * np.roll(light, (y * SUB, x * SUB), (0, 1))
            for y in range(-half, half + 1)
            for x in range(-half, half + 1)
        )
    middle = light.shape[0] // 2
    whole = light[middle % SUB :: SUB, middle % SUB :: SUB]
    model = psf["DET_DIST"].data
    n = min(len(whole), len(model))
    a, b = (v[len(v) // 2 - n // 2 :][:n, len(v) // 2 - n // 2 :][:, :n] for v in (whole, model))
    off = np.abs(a - b).max() / b.max()
    step = SUB // fine
    if step * fine != SUB:
        # Two nodes to a pixel do not fall on the ninths.
        raise ValueError(f"{band}: {fine} nodes per pixel")
    count = reach * fine + MARGIN
    grid = light[middle % step :: step, middle % step :: step]
    c = grid.shape[0] // 2
    nodes = spline_filter(grid, 3, mode="mirror")[c - count : c + count + 1, c - count : c + count + 1]
    print(f"{detector} {band}: peak {b.max():.3f}, {off:.4f} from STPSF's own pixels, "
          f"light {b.sum():.4f}, {fine} nodes per pixel, reach {reach}", flush=True)
    detector = NAMES.get(detector, detector)
    return dict(detector=detector, band=band, fine=fine, reach=reach, most=float(nodes.max())), nodes


def main():
    out, names = sys.argv[1], sys.argv[2:] or list(IMAGERS)
    tasks = [(i, d, b) for i in names for d, bands in IMAGERS[i] for b in bands.split()]
    with ProcessPoolExecutor() as pool:
        made = list(pool.map(shape, tasks))
    with gzip.open(out, "wb", 9) as file:
        for head, _ in made:
            file.write((json.dumps(head) + "\n").encode())
        file.write(b"\n")
        for head, nodes in made:
            v = nodes / head["most"]
            file.write(np.rint(32767 * np.sign(v) * np.sqrt(np.abs(v))).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
