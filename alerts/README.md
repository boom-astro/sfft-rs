# sfft-alerts

Alerts for what changed on the sky, from the calibrated images of the Roman Space Telescope that enter the public archive at [MAST](https://archive.stsci.edu). It looks for new images, subtracts earlier ones of the same sky, scores what is left, links it to objects and writes alerts in the format of [RAPID](https://github.com/Caltech-IPAC/rapid), so that brokers that read RAPID's alerts read these too. It runs on CPUs and needs nothing but the images.

```
sfft-alerts watch 1400 survey --since 2026-12-28T00:00:00
```

makes alerts for each image of program 1400 that the archive gets from that date on, until it is stopped. If it is started again, it goes on where it was. The folder `survey` then holds

| | |
|---|---|
| `alerts/` | an Avro file for each image, or more if later exposures confirm more of its detections |
| `packs/` | what was measured in each image: candidates, and maps that give the flux at any other place |
| `store.sqlite` | the images, detections, objects and light curves |
| `catalog.jsonl` | the images that the archive has |
| `images/` | images from the archive, up to 500 GB of them (`--keep`) |

`--detectors 1,2,3` takes some of the 18 detectors, to share a survey between computers, and `--near 36.5,-4.6,0.5` takes a part of the sky, here within half a degree.

## How it works

1. **References.** For each new image, up to 16 earlier ones in the same filter are chosen so that as much of it as possible is covered eight times. They are at least half a day older.
2. **Subtraction.** Roman's pixels are wider than its PSF, so no image can be resampled to another without errors on bright sources. The references are instead solved for the sky between their pixels, on a grid twice as fine, and that sky is convolved with a small kernel that varies over the detector and compared with each pixel of the new image. The new image itself is not touched: its noise stays independent from pixel to pixel, and a new source has its PSF.
3. **Errors.** The difference has the noise of both sides, measured on blank sky, and an error for bright sources, measured on the sources of the same image. On the light of a galaxy or a star, only larger changes are significant.
4. **Detection.** Sources at five times their error or more, brighter or fainter than before, are fitted with the PSF.
5. **Score.** Decision trees give each a score from 0 to 1 from 34 features: its shape in the difference and in the image before anything was done to it, how much light the references have there, streaks and bright stars nearby, flagged pixels, and what the same pixels had in the exposures just before and after, of other parts of the sky. The last ones find hot pixels and the afterglow of bright stars.
6. **Other exposures.** Exposures of the same night that hold the same place raise the score of a source that is in all of them and lower that of one that is not. On bright galaxies and around bright stars they count less, and on the spikes of bright stars not at all, as what a subtraction leaves there is in all of them too. A source that is a little further along a line in each exposure moves, as objects beyond Neptune do, and is supported by that.
7. **Objects.** Detections within 0.09″ are one object. Each object is measured in all images of its place, before and after its detection. Small errors of the images' coordinates are taken out.
8. **Alerts.** Detections with a score of 0.3 or more are written with the history of their object, its fluxes in all images, and cutouts of the new image, the reference and the difference. This is done when all exposures that a detector took in a visit are measured.

## How well it works

Sources were added to 107 real images of two programs, 300 to each, and the model was trained on them. These are the results for detectors that it was not trained on, for sources on blank sky. The depth is the error of a flux; the last columns are the shares found with a score above 0.3, by flux in units of the depth.

| Filter | Program | Images | Depth (nJy) | Other detections per image | 10–20 | 20–50 | above 50 |
|---|---|---|---|---|---|---|---|
| F062 | 1049, 60 s | 8 | 34 | 12 | 0.92 | 0.92 | 0.93 |
| F158 | 1049, 60 s | 8 | 62 | 7 | 0.87 | 0.91 | 0.91 |
| F087 | 1400, 294 s | 5 | 14 | 3 | | 0.97 | 0.96 |
| F106 | 1400, 294 s | 6 | 16 | 4 | 0.90 | 0.92 | 0.91 |
| F129 | 1400, 294 s | 3 | 17 | 4 | | 1.00 | 0.98 |
| F146 | 1400, 294 s | 6 | 9 | 4 | | 0.96 | 0.97 |
| F213 | 1400, 294 s | 3 | 72 | 3 | 1.00 | 0.92 | 0.97 |

- "Other detections" are all that were not added. Some of them really changed on the sky.
- Fluxes on blank sky are right to 1.3%.
- On the light of galaxies and stars less is found: 22–88% at 20–50 times the depth, 57–95% above. The error there comes from the sky between the pixels, and more references make it smaller.
- One image takes 5 to 7 minutes on one core, or 20 s on 32 with five images at a time, and up to 3.1 GB of memory.

## One step at a time

`watch` does this:

```
sfft-alerts search 1400 2026-12-28T00:00:00 catalog.jsonl   # what the archive got since then
sfft-alerts plan catalog.jsonl 61402.0 jobs                 # a job for each image since then (MJD)
sfft-alerts measure jobs/NAME.json packs/NAME.pack          # subtract and measure
sfft-alerts link store.sqlite packs/*.pack                  # link to objects
sfft-alerts alerts store.sqlite alerts                      # write what was not yet written
```

Only `measure` takes long, and its jobs do not depend on each other. [`osg`](osg) runs them on HTCondor. Each needs about 2 GB of images, which it gets from the archive.

`show` prints what a pack holds as JSON, `flux` gives the flux at any place in it, and `moving` lists what moves slowly.

## Training

The model is in [`model`](model), with the script that trains it. It needs jobs with sources added to them, which `fakes` chooses:

```
sfft-alerts fakes images/NAME_cal.asdf 300 250 25000        # the "fakes" of a job
sfft-alerts measure jobs/NAME.json packs/NAME.pack --model none
python model/train.py jobs packs model/roman.json --test 7,9
```

All exposures of a visit should get the same sources. Everything else that is found in one of them only counts as false.

## The alerts

They follow version 00.10 of RAPID's schemas, which are in [`schema`](schema) with their licence. Fluxes are in nanojanskys. What differs:

- Numbers of objects and detections start at 8 000 000 000 000 000, so that they cannot be mistaken for RAPID's.
- `pipelineVersion` starts with `sfft-alerts`, and `reliabilityVersion` names the model.
- Matches with catalogues of stars, galaxies and solar system objects are left empty.
- `prvDiaForcedSources` has the flux of the object in every image before the alert.

## Limits

- Many alerts are still false, mostly around bright stars. In a run on 99 new images with 530 alerts, about a quarter of 32 that were looked at seemed real.
- The first image of a place has nothing to be compared with, and makes no alerts.
- A source that was already there in the references, such as a supernova that lasts longer than the survey, only shows its change.
- Asteroids leave trails in minutes and get low scores. What moves less than 10″ per hour is found, but its alerts do not say that it moves, as the format has no place for it.
- References come from the same program.
- The model was trained on sources of 250 to 25 000 nJy, and on seven filters: not on F184.
