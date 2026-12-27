# roman-phot

Light curves of supernovae and other transients in public images of the Nancy Grace Roman Space Telescope. It reads calibrated (L2) images of the Wide Field Instrument, subtracts earlier ones of the same place with [sfft-rs](..), and measures the flux at a position. It runs on CPUs and needs nothing but the images: no calibration files, models or Python.

```
$ roman-phot 264.251933 73.207569
exposure r0108413002001002001_0007_wfi02_f158_cal.asdf
{"image":"r0108413002001002001_0007_wfi02_f158_cal.asdf","stars":140}
template r0108410002001001002_0003_wfi18_f158_cal.asdf
{"image":"r0108410002001001002_0003_wfi18_f158_cal.asdf","stars":111}
measure
{"points":[…],"left_out":[],"position":[264.25192,73.20757],"offset":0.023}
```

Each command takes a line and is answered with a line of JSON, so that a program can fetch the images one by one and delete each once it is read. All images must be in the same filter, and the templates must be from before the transient. Fluxes are in nanojanskys, an AB zero point of 31.4.

## How a flux is measured

1. **Sky.** Each image's sky is measured in cells of 64 pixels over the whole detector and subtracted.
2. **PSF.** The bright, isolated stars of the detector give its PSF, as a smooth curve on a grid three times finer than the pixels. It is scaled so that the share of the light within 10 pixels is that of the [STPSF](https://stpsf.readthedocs.io) model in the image's filter. It takes 25 stars.
3. **Same sky.** The same stars tell whether another image shows the same place, by how much their coordinates differ, and whether their zero points agree. A template that does not match is not used, and pointing errors are taken out.
4. **Subtraction.** The 1024 by 1024 pixels around the source are aligned, matched and subtracted with a 5 by 5 pixel kernel that varies over the field. It is fitted to sources without saturated stars, and not to the transient itself.
5. **Flux.** The PSF is fitted at the position in the difference. If a source is detected there with a signal-to-noise ratio of 10 or more, all images are measured at its centre. Fluxes against several templates are averaged, and so are their errors, because they share the exposure's noise.

An exposure is left out, with the reason, if it has a bad pixel within 3 pixels of the source, if its zero point is off by more than 0.1 magnitudes, if no template matches it, or if it has too few stars.

If no exposure is left, because the templates have a bad pixel there or do not match, other templates can be tried with another `measure`.

The container image `ghcr.io/boom-astro/sfft-rs` holds the program.

As a library, `Image`, `Exposure` and `light_curve` do the same, and `Image`, `Wcs`, `Sky` and `Psf` are useful on their own.
