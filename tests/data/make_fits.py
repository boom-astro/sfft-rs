"""Writes `fits.fits`, with images stored in every way that `Fits` reads, and
`fits.npz`, with their pixels as astropy 8.0 reads them."""

from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).parent
SHAPE = (17, 45)

random = np.random.default_rng(1)
sky = random.normal(200.0, 5.0, SHAPE).astype("f4")
sky[3, 7] = 40_000.0
holes = sky.copy()
holes[5, 10:20] = np.nan
zeros = sky.copy()
zeros[8, 4:9] = 0.0
counts = random.poisson(300, SHAPE).astype("i2")
wide = random.integers(-(2**31) + 2, 2**31 - 1, SHAPE, dtype="i4")
mask = np.zeros(SHAPE, "i4")
mask[4:9, 5:30], mask[6, 12], mask[10, 3:], mask[11, 44] = 7, 1, 5000, 1
packed = {
    "RICE": (sky, dict(compression_type="RICE_1", quantize_method=1, dither_seed=9999)),
    "HOLES": (holes, dict(compression_type="RICE_1", quantize_method=1, dither_seed=17)),
    "ZEROS": (zeros, dict(compression_type="RICE_1", quantize_method=2, dither_seed=3)),
    "TILES": (sky, dict(compression_type="RICE_1", tile_shape=(6, 20), quantize_method=-1)),
    "COUNTS": (counts, dict(compression_type="RICE_1")),
    "BYTES": (mask.astype("u1"), dict(compression_type="RICE_1")),
    "WIDE": (wide, dict(compression_type="RICE_1")),
    "GZIP": (sky, dict(compression_type="GZIP_1", quantize_level=0.0)),
    "SHUFFLED": (sky, dict(compression_type="GZIP_2", quantize_level=0.0)),
    "GZIPPED": (sky, dict(compression_type="GZIP_2", quantize_method=1, dither_seed=5)),
    "MASK": (mask, dict(compression_type="PLIO_1")),
}
unsigned = fits.ImageHDU(counts.astype("u2") + np.uint16(40_000), name="UNSIGNED")
parts = [fits.PrimaryHDU(), fits.ImageHDU(holes.astype("f8"), name="PLAIN"), unsigned]
parts += [fits.CompImageHDU(data, name=name, **how) for name, (data, how) in packed.items()]
fits.HDUList(parts).writeto(HERE / "fits.fits", overwrite=True)
with fits.open(HERE / "fits.fits") as file:
    np.savez_compressed(HERE / "fits.npz", **{p.name: p.data.astype("f4") for p in file[1:]})
