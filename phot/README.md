# forced-phot

Light curves of supernovae and other transients in public images. It reads calibrated images, subtracts earlier ones of the same place with [skydiff](..), and measures the flux at a position. It runs on CPUs and needs nothing but the images: no calibration files, models or Python.

| Camera | Images | Beside them |
|---|---|---|
| Roman, Wide Field Instrument | calibrated (L2) images, `*_cal.asdf` | |
| [JWST](https://mast.stsci.edu), NIRCam | calibrated exposures of one detector, `*_cal.fits` | |
| [ZTF](https://irsa.ipac.caltech.edu/ibe/docs/ztf) | exposures, `*_sciimg.fits`, and references, `*_refimg.fits` | the mask of each exposure, `*_mskimg.fits` |
| [DECam](https://astroarchive.noirlab.edu) | InstCal images, `*_ooi_*.fits.fz` | the mask of each, `*_ood_*.fits.fz` |
| [ATLAS](https://catch.astro.umd.edu) | cutouts of the exposures, 0.4° wide around the source | |

```
$ forced-phot 264.251933 73.207569
exposure r0108413002001002001_0007_wfi02_f158_cal.asdf
{"image":"r0108413002001002001_0007_wfi02_f158_cal.asdf","stars":140}
template r0108410002001001002_0003_wfi18_f158_cal.asdf
{"image":"r0108410002001001002_0003_wfi18_f158_cal.asdf","stars":111}
measure
{"points":[…],"left_out":[],"position":[264.25192,73.20757],"offset":0.023,"detected":true}
```

Each command takes a line and is answered with a line of JSON, so that a program can fetch the images one by one and delete each once it is read. All images must be from the same camera and in the same filter, and the templates must be without the transient's light. Of a DECam file, the detector with the position is read. Fluxes are in nanojanskys, an AB zero point of 31.4.

`roman-phot` is the same program under another name.

## How a flux is measured

1. **Sky.** Each image's sky is measured in cells over the whole detector and subtracted. For ZTF, DECam and ATLAS its scatter is the noise, with the noise of the sources' own light from the gain. In ZTF's images the electrons of the sky limit it, because faint stars scatter a crowded sky too: in M31, fluxes at 48 empty places scatter by 0.88 of their errors, next to 0.96 in an ordinary field. The files of Roman and JWST have the noise of each pixel. The stripes that slow noise leaves along NIRCam's rows are taken out. The spikes of bright stars are left out for JWST, and for Roman where the field is not crowded, because they turn with the telescope.
2. **PSF.** Bright, isolated stars of the detector give its PSF, as a smooth curve on a grid finer than the pixels. ZTF, DECam and ATLAS use the 100 stars nearest to the source, because stars change across their detectors. It takes 12 stars, which give fluxes within 1% of those with 50 or 150; where few are bright, fainter ones count too. NIRCam's images of empty fields have fewer than that, so its PSFs come from [STPSF](https://stpsf.readthedocs.io), as shapes for each detector and filter that the program holds, and the stars that there are correct them by up to a tenth.
3. **Same sky.** The same stars tell whether another image shows the same place, by how much their coordinates differ, and whether their zero points agree. A template that does not match is not used, and pointing errors are taken out, with their change across the image where enough stars tell. Where stars are few, the brightest sources of all kinds do this, and an image that has too few in common with one template is placed through another.
4. **Subtraction.** The part of the image around the source is aligned, matched and subtracted with a small kernel, which for ZTF and DECam varies over the field. It is fitted to sources without saturated stars, and not to the transient itself. With too few sources for a fit, or where it only follows the noise or a spike that turned, each image is convolved with the PSF of the other. Roman's stars are too sharp to be aligned without a trace, so those of the template near the source are measured there and taken out of both images first, each with its own PSF.
5. **Flux.** The PSF is fitted at the position in the difference. If a source is detected there with a signal-to-noise ratio of 10 or more, all images are measured at its centre. If not, they are measured at the star of the templates within a pixel of the position, if there is one. When another filter shows where the source is, give that position followed by `known`, and the star is not used. For an AGN, give the position followed by `nucleus`: catalogs can be 0.2 arcseconds off, and it is then measured at the brightest light of the templates within 0.35 arcseconds. Fluxes against several templates are averaged, and so are their errors, because they share the exposure's noise. For Roman and JWST, 2% of the flux in the template is added to the error, because the same star or galaxy differs by about that much between two images. The same fit in the templates gives the `reference` flux, with any light of a galaxy under the source. Added to the difference, it gives the brightness of an AGN or a variable star.

An exposure is left out, with the reason, if bad pixels hide more than a tenth of the source, if its zero point is off by more than 0.1 magnitudes, if no template matches it, or if it has too few stars.

If no exposure is left, because the templates have a bad pixel there or do not match, other templates can be tried with another `measure`.

## What the zero points mean

A zero point holds for a certain part of a star's light, and the PSF is scaled to that part:

- **Roman**: all of it. The share within 10 pixels is that of the [STPSF](https://stpsf.readthedocs.io) model in the image's filter. The same stars in 99 images of all 18 detectors agree to 0.025 mag.
- **JWST**: all of it, as the STPSF models have it.
- **ZTF**: the flux of IPAC's PSF fits, which the header compares with the light within 7 pixels.
- **DECam**: all of it. NOIRLab does not say so, and it is not quite right: in one r-band image, 464 stars on ten detectors came out 0.059 mag brighter than in DES DR2, by the same amount at every brightness and colour and with a scatter of 0.013 mag between detectors. Compare fluxes with a catalogue before you rely on them to better than this. The versions for the Legacy Surveys (`_ls9`, `_ls10`) have no zero point and are refused; take `_v1`, `_v2` or `_vx`. A file `NAME.zero` beside `NAME.fits.fz`, with a number, replaces the zero point of the header.

- **ATLAS**: all of it. The files have no masks, so a cosmic ray on the source is not noticed.

The fluxes have no colour corrections.

## How well it works

Real stars were dimmed and added to real images at empty places, and measured against another image:

| | Measured over added flux |
|---|---|
| ZTF, three nights, 27 stars | 1.005, 1.002 and 0.993 |
| DECam, one pair, 12 stars | 0.990 |

For ATLAS, the fluxes of 14 transients are 1.01 times those of the [ATLAS forced photometry server](https://fallingstar-data.com/forcedphot), with a scatter of 0.05. Where there is no transient, those of 19 places scatter 10% less than the server's.

For JWST, six supernovae in COSMOS were measured in F115W and F150W, a year after or before the templates. Next to the [published](https://arxiv.org/abs/2601.08931) magnitudes, which are those at the brightest, five are within 0.3 mag, and the sixth is 0.3 mag fainter in F150W and 1.7 in F115W. Fluxes from different exposures of a visit scatter by 1.2 times their errors.

A ZTF light curve of five nights takes 9 s on one core and 0.6 GB of memory.

## Use

The container image `ghcr.io/boom-astro/skydiff` holds the program.

As a library, `Image`, `Exposure` and `light_curve` do the same, and `Wcs`, `Sky` and `Psf` are useful on their own. For another camera, fill in an `Image` from its files, with the `Camera` that says how to treat them.

## Further documentation

- [Full stdin/stdout JSON protocol & Rust library reference](../docs/forced-phot-protocol.md)
- [Supported surveys, zero points, masks & adding a camera](../docs/surveys.md)
- [Benchmarks & testing](../docs/benchmarks.md)
