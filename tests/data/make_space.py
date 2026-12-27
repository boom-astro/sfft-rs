"""Writes space.npz, the answers of SFFT's flow for space images (SpaceSFFT_Flow of
Roman-Supernova-PIT/sfft) and of astropy's WCS that tests/space.rs expects.

    python make_space.py <checkout of that repository>
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, sys.argv[1])
from sfft.SpaceSFFTFlow import SpaceSFFT_Flow
from sfft.utils.PatternRotationCalculator import PatternRotation_Calculator

rng = np.random.default_rng(2)
SHAPE = (56, 48)
SCALE = 0.11 / 3600


def header(angle, projection="TAN", shape=SHAPE, scale=SCALE, crval=(264.25, 73.2), **more):
    c, s = np.cos(np.radians(angle)) * scale, np.sin(np.radians(angle)) * scale
    cards = {
        "NAXIS": 2, "NAXIS1": shape[1], "NAXIS2": shape[0],
        "CTYPE1": f"RA---{projection}", "CTYPE2": f"DEC--{projection}",
        "CRVAL1": crval[0], "CRVAL2": crval[1],
        "CRPIX1": shape[1] / 2 + 0.3, "CRPIX2": shape[0] / 2 - 1.2,
        "CD1_1": -c, "CD1_2": s, "CD2_1": s, "CD2_2": c,
    }  # fmt: skip
    return fits.Header(cards | more)


out = {}

# Large images, so that the distortion moves pixels by tens of pixels.
big = dict(shape=(4096, 4096), scale=0.26 / 3600)
sip = dict(A_ORDER=3, B_ORDER=2, A_2_0=2e-6, A_1_1=-3e-6, A_0_3=4e-10, B_0_2=-2.5e-6, B_1_1=1e-6)
tpv = dict(PV1_0=0.001, PV1_1=1.01, PV1_2=0.002, PV1_3=0.0004, PV1_4=0.01, PV1_7=0.03, PV1_9=-0.02,
           PV1_11=0.01, PV2_0=-0.002, PV2_1=0.99, PV2_2=-0.001, PV2_5=0.02, PV2_10=0.04, PV2_17=0.05)  # fmt: skip
pc = header(30, **big, LONPOLE=170.0)
for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
    pc[key.replace("CD", "PC")] = pc.pop(key) / SCALE
pc["CDELT1"], pc["CDELT2"] = SCALE, SCALE
headers = {
    "pc": pc,
    "sip": header(-70, "TAN-SIP", **big, **sip),
    "tpv": header(200, "TPV", **big, **tpv, crval=(0.01, -45.0)),
    "pole": header(10, **big, crval=(30.0, 90.0)),
}
x, y = rng.uniform(0, 4095, (2, 30))
out["wcs_position"] = np.stack([y, x], 1)
for name, h in headers.items():
    out[f"wcs_{name}_header"] = np.frombuffer(h.tostring().encode(), np.uint8)
    out[f"wcs_{name}_sky"] = np.stack(WCS(h).all_pix2world(x, y, 0), 1)

small = dict(A_ORDER=2, B_ORDER=2, A_2_0=2e-5, A_1_1=-3e-5, B_0_2=1e-5, B_2_0=2e-5)
target, template = header(12, "TAN-SIP", **small), header(35, "TAN-SIP", **small)
yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]].astype(float)
psf_yy, psf_xx = np.mgrid[-7:8, -7:8]


def gaussian(dy, dx, sy, sx):
    return np.exp(-(dy**2) / 2 / sy**2 - dx**2 / 2 / sx**2) / (2 * np.pi * sy * sx)


sx, sy = rng.uniform(4, SHAPE[1] - 5, 40), rng.uniform(4, SHAPE[0] - 5, 40)
flux = 10 ** rng.uniform(1.5, 3.5, 40)
images, masks, psfs, variances = [], [], [], []
for h, widths, noise in ((target, (0.8, 0.9), 1.0), (template, (0.9, 0.75), 0.7)):
    px, py = WCS(h).all_world2pix(*WCS(target).all_pix2world(sx, sy, 0), 0)
    clean = sum(f * gaussian(yy - b, xx - a, *widths) for f, a, b in zip(flux, px, py))
    images.append(clean + rng.normal(0, noise, SHAPE))
    masks.append(clean > 3)
    psfs.append(gaussian(psf_yy, psf_xx, *widths))
    variances.append(noise**2 + 0.05 * clean)

# SFFT's axes are x, then y; it swaps the inputs itself.
flow = SpaceSFFT_Flow(
    target, template, 1.0, 0.7, *images, *variances, *masks, *psfs,
    GKerHW=2, KerPolyOrder=1, BACKEND_4SUBTRACT="Numpy", NUM_CPU_THREADS_4SUBTRACT=2,
    Consider_Matching_Kernel=True,
)  # fmt: skip
flow.resample_image_mask_psf()
flow.cross_convolve()
flow.sfft_subtract()
flow.find_decorrelation()
out |= {
    "target_header": np.frombuffer(target.tostring().encode(), np.uint8),
    "template_header": np.frombuffer(template.tostring().encode(), np.uint8),
    "target": images[0], "template": images[1],
    "target_variance": variances[0], "template_variance": variances[1],
    "target_psf": psfs[0], "template_psf": psfs[1],
    "angle": np.array([PatternRotation_Calculator.PRC(template, target)]),
    "aligned": flow.PixA_resamp_object.T,
    "aligned_variance": flow.PixA_resamp_objectVar.T,
    "aligned_psf": flow.PSF_resamp_object.T,
    "matched_target": flow.PixA_Ctarget.T,
    "matched_template": flow.PixA_Cresamp_object.T,
    "matched_psf": flow.PSF_Ctarget.T,
    "difference": flow.PixA_DIFF.T,
    "kernel": flow.MATCH_KERNEL.T,
    "decorrelated": flow.apply_decorrelation(flow.PixA_DIFF),
    "decorrelated_psf": flow.apply_decorrelation(flow.PSF_Ctarget),
}  # fmt: skip
# SFFT leaves the matching kernel out of the variance, so take it out of the filter too.
flow.Consider_Matching_Kernel = False
flow.find_decorrelation()
out["variance"] = flow.create_variance_image()

np.savez_compressed(
    Path(__file__).with_name("space.npz"), **{k: np.ascontiguousarray(v) for k, v in out.items()}
)
