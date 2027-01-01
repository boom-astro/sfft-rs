# `forced-phot` Protocol & Library Reference

`forced-phot` (also installed as `roman-phot`) measures forced-photometry light curves at a sky coordinate across public calibrated images from Roman, JWST NIRCam, ZTF, DECam, and ATLAS.

It communicates over line-delimited stdin/stdout JSON so a calling script can download one image at a time, stream its path to `forced-phot`, and immediately delete the file from disk once answered.

---

## Invocation

```bash
forced-phot RIGHT_ASCENSION DECLINATION [known | nucleus]
```

| Positional Argument | Meaning |
|---|---|
| `RIGHT_ASCENSION`, `DECLINATION` | Target sky coordinates in decimal degrees (ICRS). |
| *(omitted — `Aim::Near`)* | Default mode. If a transient is detected at ≥10σ in the differences, re-centers on its fitted position; otherwise snaps to a template star within `1.0 px` if one exists, else measures at the given coordinate. |
| `known` (`Aim::Known`) | Position is already precisely known (e.g. from another filter). Does not snap to nearby template stars; only re-centers if detected at ≥10σ. |
| `nucleus` (`Aim::Nucleus`) | For AGNs / nuclear transients where catalog coordinates can be off by ~0.2″: centers on the brightest peak of the templates within `0.35″`. |

All exposures and templates passed in one session must be from the **same camera and filter**. All images adopt the crowded-field flag detected on the first exposure.

---

## Commands (stdin) & Responses (stdout)

Each non-empty stdin line is `COMMAND [PATH]`, answered with one compact JSON object on stdout and flushed immediately.

### 1. `exposure PATH` / `template PATH`

Reads and extracts a cutout around `(RA, DEC)`, subtracts sky, estimates the PSF, and finds astrometric/photometric tie stars. Once answered, `PATH` is no longer accessed on disk.

**Success response:**
```json
{"image":"r0108413002001002001_0007_wfi02_f158_cal.asdf","stars":140}
```

**Failure response** (file missing, wrong filter, target off detector, too few stars for PSF, etc.):
```json
{"image":"bad_image.fits","error":"it is in ZTF_r, and the others in ZTF_g"}
```

- Failed `exposure` entries are recorded and re-reported in `left_out` when `measure` runs.
- Failed `template` entries are reported in the immediate JSON error line and ignored.

### 2. `measure`

Matches every loaded exposure against the loaded templates, subtracts, centers the target according to the chosen `Aim`, and returns the full light curve.

**Important:** `measure` clears the loaded `template` list afterward while keeping `exposure` entries intact. If no points were measured (for example, because a template had bad pixels at the target), you can feed a different set of `template` commands and call `measure` again without re-reading the exposures.

**Response schema:**
```json
{
  "points": [
    {
      "image": "r0108413002001002001_0007_wfi02_f158_cal.asdf",
      "band": "F158",
      "mjd": 61380.12345,
      "flux": 412.6,
      "error": 18.4,
      "reference": 1250.3,
      "reference_error": 24.1,
      "zero_point": -0.012,
      "stars": 48,
      "templates": ["r0108410002001001002_0003_wfi18_f158_cal.asdf"]
    }
  ],
  "left_out": [
    {
      "image": "r0108413002001002001_0008_wfi02_f158_cal.asdf",
      "why": "bad pixels under the source"
    }
  ],
  "position": [264.25192, 73.20757],
  "offset": 0.023,
  "detected": true
}
```

#### Field Reference

| Field | Type | Description |
|---|---|---|
| `points[].image` | `string` | Basename of the exposure file |
| `points[].band` | `string` | Filter name (e.g. `F158`, `F115W`, `ZTF_r`, `DECam_g`, `ATLAS_o`) |
| `points[].mjd` | `number` | Midpoint Modified Julian Date of the exposure |
| `points[].flux`, `error` | `number` | Difference flux and 1σ error in **nanojanskys** (AB ZP = `31.4`). For Roman and JWST, `error` includes `2%` of the template flux in quadrature to reflect underlying star/galaxy subtraction systematics. |
| `points[].reference`, `reference_error` | `number \| null` | Baseline flux and error at the same position in the templates (including host galaxy/star light); `null` if hidden by bad pixels. Add `flux + reference` for total brightness of an AGN or variable star. |
| `points[].zero_point` | `number \| null` | Exposure zero-point offset relative to the templates in magnitudes (`null` if too few tie stars) |
| `points[].stars` | `integer` | Number of matched tie stars used for the zero-point check |
| `points[].templates` | `string[]` | Basenames of the templates averaged for this measurement |
| `left_out[].image`, `why` | `string` | Unmeasured exposures and reason (see below) |
| `position` | `[ra, dec]` | Final sky coordinates (degrees) used for all flux measurements |
| `offset` | `number \| null` | Distance in arcseconds between `position` and the requested coordinate (`null` if unchanged) |
| `detected` | `boolean` | `true` if `position` came from a ≥10σ detection in the difference images rather than the input coordinate or a template star |

#### Standard `left_out` Reasons (`phot::LeftOut`)

| `why` string | Cause |
|---|---|
| `"no template matches it"` | Fewer than 5 shared stars (or `< 50%` of expected stars), or flux-scale disagreement >20% |
| `"bad pixels under the source"` | Missing/masked pixels hide more than 10% of the PSF weight at the source |
| `"its stars disagree with the zero point"` | Exposure zero point differs from the other epochs by more than `0.1 mag` |
| `"the subtraction failed"` | SFFT/convolution match failed to produce a valid difference |
| *(read-time error message)* | File failed during `exposure PATH` (I/O, WCS, filter mismatch, insufficient stars for PSF) |

---

## Rust Library Usage (`phot` crate)

The `forced-phot` crate exposes its building blocks for custom Rust pipelines:

```rust
use phot::{Aim, Exposure, Image, light_curve};

let target = [264.251933, 73.207569];
let exp = Exposure::new(Image::open(science_path, target)?, target)?;
let tmpl = Exposure::new(Image::open(template_path, target)?, target)?;
let curve = light_curve(&[exp], &[tmpl], target, Aim::Near);
```

- `Image::open(path, position)` auto-detects Roman, JWST, ZTF, DECam, or ATLAS and reads only the relevant detector/extension.
- `Exposure::new(image, position)` extracts the camera's configured cutout (`1024²` or `2048²`) around `position`; `Exposure::whole(image)` processes the entire detector (used by `skydiff-alerts`).
- `Sky`, `Psf`, `Wcs`, `find_sources`, and `find_stars` are also public for standalone use.
