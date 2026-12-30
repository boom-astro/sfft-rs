"""Writes small images as IRSA has those of ZTF, NOIRLab those of DECam and NASA's
Planetary Data System those of ATLAS. The first pixel of each row holds the row's number plus 1000."""

from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).parent
ZTF = "ztf_20180619298125_000584_zr_c15_o_q2_"
DECAM = "c4d_180802_062754_"
ATLAS = "02a58995o0131o.fits"


def sky(ra, dec, scale, shape):
    keys = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra, "CRVAL2": dec}
    keys.update({"CRPIX1": shape[1] / 2, "CRPIX2": shape[0] / 2})
    return fits.Header(keys | {"CD1_1": -scale, "CD2_2": scale})


def rows(shape):
    image = np.full(shape, 200, "f4")
    image[:, 0] = 1000 + np.arange(shape[0])
    return image


shape = (12, 16)
header = sky(244.0, 22.0, 2.8e-4, shape)
header.update({"DBRCID": 57, "DBFID": 2, "MAGZP": 26.4, "SATURATE": 50_000.0})
exposure = header.copy()
exposure.update({"NFRAMES": 8, "OBSMJD": 58288.25, "EXPTIME": 30.0})
exposure.update({"FIXAPERS": "2,3,4,6,10,14", "APCOR5": -0.02, "APCOR6": 0.01})
mask = np.zeros(shape, "i2")
# A source, a source with a cosmic ray, and a saturated pixel.
mask[2, 3], mask[2, 4], mask[2, 5] = 2, 2 + 128, 256
fits.writeto(HERE / f"{ZTF}sciimg.fits", rows(shape), exposure, overwrite=True)
fits.writeto(HERE / f"{ZTF}mskimg.fits", mask, header, overwrite=True)
stack = header.copy()
stack.update({"NFRAMES": 15, "MEDSCL": 1.2})
fits.writeto(HERE / "ztf_000584_zr_c15_q2_refimg.fits", rows(shape), stack, overwrite=True)

first = fits.PrimaryHDU()
first.header.update({"INSTRUME": "DECam", "FILTER": "i DECam SDSS c0003 7835.0 1470.0"})
first.header.update({"MJD-OBS": 58332.25, "EXPTIME": 330.0, "MAGZERO": 31.4, "PLVER": "V5.5"})
shape = (20, 10)
parts = {"S20": sky(316.8, -66.0, 7.3e-5, shape), "S21": sky(316.9, -66.0, 7.3e-5, shape)}
for i, header in enumerate(parts.values()):
    header.update({"ARAWGAIN": 4.2 + i, "SATURATE": 50_000.0})
images = [rows(shape) + 100 * i for i in range(2)]
masks = [np.zeros(shape, "i4") for _ in range(2)]
# In the second detector, a cosmic ray and a pixel that differs between exposures.
masks[1][6, 2], masks[1][6, 3] = 5, 7
for kind, data, how in [
    ("ooi", images, dict(compression_type="RICE_1", quantize_method=1, quantize_level=-0.01)),
    ("ood", masks, dict(compression_type="PLIO_1")),
]:
    pairs = list(zip(parts.items(), data))
    if kind == "ood":
        pairs.reverse()
    compressed = [fits.CompImageHDU(d, h, name=name, **how) for (name, h), d in pairs]
    fits.HDUList([first, *compressed]).writeto(HERE / f"{DECAM}{kind}_i_v1.fits.fz", overwrite=True)

shape = (12, 16)
header = sky(137.0, 14.7, 5.17e-4, shape)
header.update({"CTYPE1": "RA---TPV", "CTYPE2": "DEC--TPV", "PV1_1": 1.0, "PV2_1": 1.0})
# The distortion is there twice, and only that of CTYPE counts.
header.update({"A_ORDER": 2, "B_ORDER": 2, "A_2_0": 1e-3, "B_0_2": 1e-3})
header.update({"OBSNAME": "02a58995o0131o", "FILTER": "o", "MJD-OBS": 58995.25, "EXPTIME": 30.0})
header.update({"MAGZPT": 22.5, "GAIN": 2.05, "SATURATE": 39024})
image = rows(shape).astype("u2")
image[2, 4] = 0
fits.writeto(HERE / ATLAS, image, header, overwrite=True)
