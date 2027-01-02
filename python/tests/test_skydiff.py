import json

import numpy as np
import pytest
import skydiff
from skydiff import batch

SHAPE = (300, 360)
TRANSIENT = (150, 171, 400.0)


def header(shift):
    cards = {
        "CTYPE1": "'RA---TAN'",
        "CTYPE2": "'DEC--TAN'",
        "CRVAL1": 150.0,
        "CRVAL2": 2.0,
        "CRPIX1": 180.0 + shift,
        "CRPIX2": 150.0 - 2 * shift,
        "CD1_1": -7e-5,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": 7e-5,
    }
    return "\n".join(f"{key:8}= {value}" for key, value in cards.items())


def star(y, x, width):
    return np.exp(-(y**2 + x**2) / 2 / width**2) / (2 * np.pi * width**2)


def exposure(width, sigma, scale, shift, transient, seed):
    random = np.random.default_rng(1)
    noise = np.random.default_rng(seed)
    y, x = np.indices(SHAPE)
    clean = np.zeros(SHAPE)
    for _ in range(150):
        y0, x0 = random.uniform(0, SHAPE[0]), random.uniform(0, SHAPE[1])
        clean += (
            scale * 10 ** random.uniform(2, 3.5) * star(y - y0 + 2 * shift, x - x0 - shift, width)
        )
    sources = clean > 3 * sigma
    if transient:
        y0, x0, flux = TRANSIENT
        sources[y0 - 12 : y0 + 13, x0 - 12 : x0 + 13] = False
        clean += flux * star(y - y0, x - x0, width)
    variance = sigma**2 + 0.02 * clean
    image = clean + noise.normal(size=SHAPE) * np.sqrt(variance)
    image[40:44, 60:200] = np.nan
    offsets = np.arange(25) - 12
    psf = star(offsets[:, None], offsets[None, :], width)
    return skydiff.Exposure(image, variance, psf, sigma, sources, header(shift))


@pytest.fixture(scope="module")
def pair():
    science = exposure(1.4, 1.2, 0.8, 0.0, True, 5)
    reference = exposure(1.2, 1.0, 1.0, 1.3, False, 6)
    return science, reference


def test_a_transient_keeps_its_flux(pair):
    science, reference = pair
    d = skydiff.subtract(science, reference, device="cpu")
    psf = d.psf(science.psf)
    y, x, flux = TRANSIENT
    at = np.s_[y - 12 : y + 13, x - 12 : x + 13]
    error = np.sqrt((psf**2 * d.variance[at]).sum()) / (psf**2).sum()
    measured = (psf * d.image[at]).sum() / (psf**2).sum()
    assert abs(measured - flux) < 4 * error
    assert d.image.shape == SHAPE and d.image.dtype == np.float32
    assert np.isnan(d.image[42, 100])
    assert abs(d.scale_at(150, 180) - 0.8) < 0.01
    assert abs(d.kernel_at(150, 180).sum() - d.scale_at(150, 180)) < 1e-12
    pulls = (d.image / np.sqrt(d.variance))[60:-60, 60:-60]
    assert abs(np.nanstd(pulls[np.abs(pulls) < 5]) - 1) < 0.03


def test_arrays_of_any_layout_give_the_same(pair):
    science, reference = pair
    expected = skydiff.subtract(science, reference, device="cpu").image
    turned = skydiff.Exposure(
        np.asfortranarray(science.image).astype(">f4"),
        np.asfortranarray(science.variance),
        science.psf,
        science.sky_sigma,
        science.sources.astype(np.uint8),
        science.header,
    )
    assert np.array_equal(
        skydiff.subtract(turned, reference, device="cpu").image, expected, equal_nan=True
    )


def test_wrong_input_is_refused(pair):
    science, reference = pair
    with pytest.raises(ValueError, match="device"):
        skydiff.subtract(science, reference, device="tpu")
    with pytest.raises(ValueError, match="headers"):
        bare = skydiff.Exposure(
            *(getattr(reference, f) for f in ("image", "variance", "psf", "sky_sigma", "sources"))
        )
        skydiff.subtract(science, bare, device="cpu")
    with pytest.raises(ValueError, match="shape"):
        small = skydiff.Exposure(
            science.image, science.variance[1:], science.psf, 1.0, science.sources
        )
        skydiff.subtract(small, small, device="cpu")


def test_sources_are_found_and_left_out(pair):
    science, _ = pair
    find = lambda **kwargs: skydiff.find_sources(
        science.image, science.sky_sigma, science.psf, **kwargs
    )
    found = find()
    assert found.dtype == bool and found.shape == SHAPE
    assert 0.05 < found.mean() < 0.6
    assert found[science.sources & np.isfinite(science.image)].mean() > 0.95
    y, x, _ = TRANSIENT
    assert found[y, x] and not find(exclude=[(y, x), (np.nan, 3.0)])[y, x]
    peak = np.nanmax(science.image)
    assert not find(saturation=peak)[science.image == peak].any()
    assert find(threshold=50).sum() < found.sum()


def test_a_repeated_fit_leaves_out_what_changed(pair):
    science, reference = (
        skydiff.Exposure(
            e.image.copy(),
            e.variance,
            e.psf,
            e.sky_sigma,
            skydiff.find_sources(e.image, e.sky_sigma, e.psf),
            e.header,
        )
        for e in pair
    )
    y, x, flux = TRANSIENT
    science.image[y - 12 : y + 13, x - 12 : x + 13] += np.float32(20 * flux) * science.psf
    once = skydiff.subtract(science, reference, change_sigma=None, device="cpu")
    again = skydiff.subtract(science, reference, device="cpu")
    assert once.changed == 0 < again.changed
    assert again.changed + again.fitted == once.fitted
    assert abs(again.scale_at(150, 180) - 0.8) < 0.01


def test_transients_are_found_and_told_from_cosmic_rays(pair):
    science, reference = pair
    y, x, flux = TRANSIENT
    hit = skydiff.Exposure(**vars(science))
    hit.image = science.image.copy()
    hit.image[200:203, 250] += 90
    d = skydiff.subtract(hit, reference, device="cpu")
    found = skydiff.find_transients(d, science.psf)
    near = lambda y, x: found[np.hypot(found["y"] - y, found["x"] - x) < 1.5]
    star, cosmic_ray = near(y, x)[0], near(201, 250)[0]
    assert abs(star["flux"] - flux) < 4 * star["error"]
    assert star["like_a_star"] and star["misfit"] < 0.1
    assert not cosmic_ray["like_a_star"] and cosmic_ray["misfit"] > 0.3
    assert len(skydiff.find_transients(d, science.psf, threshold=60)) < len(found)


def test_a_failed_subtraction_leaves_the_light_of_bright_sources(pair):
    science, reference = pair
    good = skydiff.subtract(science, reference, device="cpu").residual(science.sources)
    apart = skydiff.Exposure(**{**vars(science), "header": header(6.0)})
    bad = skydiff.subtract(apart, reference, device="cpu").residual(science.sources)
    assert good < 0.05 and bad > 0.2
    nothing = np.zeros(SHAPE, bool)
    assert skydiff.subtract(science, reference, device="cpu").residual(nothing) is None


def test_the_residual_of_a_part_needs_bright_sources(pair):
    science, reference = pair
    d = skydiff.subtract(science, reference, device="cpu")
    whole = d.residuals(science.sources, parts=1)
    assert whole.shape == (1, 1) and whole[0, 0] == d.residual(science.sources)
    parts = d.residuals(science.sources)
    assert parts.shape == (4, 4) and np.isnan(parts).any() and not (parts > 0.1).any()
    with pytest.raises(skydiff.InputError):
        d.residuals(science.sources, parts=0)


def test_peaks_from_cosmic_rays_and_holes_are_doubted(pair):
    hit, holed = (skydiff.Exposure(**{**vars(e), "image": e.image.copy()}) for e in pair)
    hit.image[230, 90] += 200
    offsets = np.arange(25) - 12
    # The reference is shifted by (2.6, -1.3) pixels.
    holed.image[53 - 12 : 53 + 13, 279 - 12 : 279 + 13] -= np.float32(400) * star(
        offsets[:, None], offsets[None, :], 1.2
    )
    d = skydiff.subtract(hit, holed, device="cpu")
    found = skydiff.find_transients(d, hit.psf)
    doubts = skydiff.check_transients(found, hit, holed)
    at = lambda y, x: doubts[np.hypot(found["y"] - y, found["x"] - x) < 2][0]
    assert not any(at(*TRANSIENT[:2]))
    assert at(230, 90)["cosmic_ray"] and not at(230, 90)["hole"]
    hole = found[doubts["hole"]]
    assert len(hole) == 1 and hole["flux"] > 0
    mask = skydiff.find_cosmic_rays(hit.image, hit.variance, hit.psf)
    assert mask[230, 90] and mask.sum() < 5
    assert len(skydiff.check_transients(found[:0], hit, holed)) == 0


def test_a_stack_goes_deeper_than_its_layers(pair):
    _, reference = pair
    layers = []
    for seed in range(4):
        science = exposure(1.4, 1.2, 0.8, 0.4 * seed, False, 20 + seed)
        d = skydiff.subtract(science, reference, device="cpu")
        layers.append(skydiff.Layer(d, science.psf, science.header, scale=1.0))
    one = skydiff.Stack(layers[:1])
    stack = skydiff.Stack(layers, header=reference.header, shape=(280, 350))
    assert stack.flux.shape == stack.error.shape == stack.used.shape == (280, 350)
    assert stack.used.max() == 4
    assert np.nanmedian(stack.error) < 0.8 * np.nanmedian(one.error)
    sky = (stack.used == 4) & (np.abs(stack.flux) < 5 * stack.error)
    assert abs(np.std((stack.flux / stack.error)[sky]) - 1) < 0.1
    with pytest.raises(skydiff.InputError):
        skydiff.Stack([])


def test_zogy_measures_a_transient(pair):
    science, reference = pair
    d = skydiff.subtract_zogy(science, reference)
    y, x, true = TRANSIENT
    flux, error = d.flux_at(y, x)
    assert abs(flux - true) < 4 * error and d.corrected_score[y, x] > 10
    assert abs(flux - d.flux[y, x]) < 1e-3 * error and abs(error - d.error[y, x]) < 1e-3
    assert d.image.shape == SHAPE and d.image.dtype == np.float32
    assert np.isnan(d.image[42, 100]) and d.flux_at(42.0, 130.0) is None
    assert d.covered[42, 130] < 0.5 and d.covered[y, x] == 1
    assert abs(d.scale - 0.8) < 0.01 and np.hypot(*d.shift) < 0.05
    assert d.fitted > 1000 and d.residual(science.sources) < 0.05
    assert abs(d.psf(science.psf).sum() - 1) < 0.01
    assert abs(np.nanstd(d.corrected_score[np.abs(d.corrected_score) < 5]) - 1) < 0.03
    found = skydiff.find_transients(d, science.psf)
    star = found[np.hypot(found["y"] - y, found["x"] - x) < 1.5][0]
    assert star["like_a_star"] and abs(star["flux"] - flux) < error


def test_a_stack_takes_differences_of_zogy(pair):
    _, reference = pair
    y, x, true = TRANSIENT
    layers = []
    for seed in range(4):
        science = exposure(1.4, 1.2, 0.8, 0.0, True, 20 + seed)
        d = skydiff.subtract_zogy(science, reference)
        layers.append(skydiff.Layer(d, science.psf, science.header))
    stack = skydiff.Stack(layers)
    flux, error = stack.flux[y, x], stack.error[y, x]
    assert abs(flux - true) < 4 * error
    # The noise of the reference, which the layers share, does not average out.
    assert 0.5 < error / d.error[y, x] < 0.9


def test_zogy_takes_psfs_that_vary_and_a_known_calibration(pair):
    science, reference = pair
    known = skydiff.Calibration(0.8)
    d = skydiff.subtract_zogy(science, reference, calibration=known)
    assert (d.scale, d.background, d.shift, d.fitted) == (0.8, 0, (0, 0), 0)
    stamps = np.broadcast_to(science.psf, (2, 3, 25, 25))
    same = skydiff.subtract_zogy(
        science, reference, calibration=known, psfs=(stamps, None), part=100
    )
    assert np.nanmax(np.abs(same.flux - d.flux) / d.error) < 0.05
    with pytest.raises(ValueError, match="interpolation"):
        skydiff.subtract_zogy(science, reference, interpolation="nearest")
    with pytest.raises(ValueError, match="device"):
        skydiff.subtract_zogy(science, reference, device="tpu")
    with pytest.raises(skydiff.SkydiffError):
        skydiff.subtract_zogy(science, reference, calibration=skydiff.Calibration(-1.0))
    cpu = skydiff.subtract_zogy(science, reference, calibration=known, device="cpu")
    assert np.allclose(cpu.image, d.image, equal_nan=True)
    if skydiff.device_count() > 0:
        gpu = skydiff.subtract_zogy(science, reference, calibration=known, device="gpu")
        assert np.allclose(gpu.image, cpu.image, atol=1e-4, equal_nan=True)


def test_errors_tell_what_went_wrong(pair):
    science, reference = pair
    dark = skydiff.Exposure(**{**vars(science), "sources": np.zeros(SHAPE, bool)})
    with pytest.raises(skydiff.FitError):
        skydiff.subtract(dark, reference, device="cpu")
    small = skydiff.Exposure(**{**vars(science), "variance": science.variance[1:]})
    with pytest.raises(skydiff.InputError):
        skydiff.subtract(small, reference, device="cpu")
    assert issubclass(skydiff.InputError, ValueError)


def test_a_batch_goes_on_where_it_stopped(tmp_path):
    log, calls = tmp_path / "log.jsonl", []

    def work(name):
        calls.append(name)
        if name == "bad":
            raise skydiff.FitError("too few pixels")
        if name == "absent" and calls.count(name) == 1:
            raise FileNotFoundError(name)
        return {"flux": len(name)}

    names = ["good", "bad", "absent"]
    assert batch.run(work, names, log, workers=2) == {
        "done": 1,
        "FitError": 1,
        "FileNotFoundError": 1,
    }
    with log.open("a") as file:
        file.write('{"task": "late", "resu')
    assert batch.run(work, [*names, "late"], log) == {"done": 2}
    assert sorted(calls) == ["absent", "absent", "bad", "good", "late"]
    lines = batch.read(log)
    assert lines["bad"]["message"] == "too few pixels" and lines["late"]["result"] == {"flux": 4}
    assert all(json.loads(line) for line in log.read_text().splitlines() if line.endswith("}"))


def test_the_device_can_be_chosen():
    try:
        skydiff.set_device("cpu")
        assert skydiff.get_device() == "cpu"
        with pytest.raises(ValueError):
            skydiff.set_device("gpu:x")
    finally:
        skydiff.set_device(None)
    assert skydiff.get_device() == ("gpu" if skydiff.device_count() else "cpu")


@pytest.mark.skipif(skydiff.device_count() > 0, reason="there is a GPU")
def test_a_missing_gpu_is_an_error(pair):
    with pytest.raises(RuntimeError, match="GPU"):
        skydiff.subtract(*pair, device="gpu")


@pytest.mark.skipif(skydiff.device_count() == 0, reason="needs a GPU")
def test_a_gpu_gives_the_same(pair):
    cpu, gpu = (skydiff.subtract(*pair, device=device) for device in ("cpu", "gpu"))
    assert gpu.fitted == cpu.fitted
    np.testing.assert_allclose(gpu.image, cpu.image, atol=1e-3)
    np.testing.assert_allclose(gpu.variance, cpu.variance, rtol=1e-5)


def test_finer_tiles_make_a_reference(pair):
    science, _ = pair
    random = np.random.default_rng(1)
    stars = [
        (random.uniform(0, SHAPE[0]), random.uniform(0, SHAPE[1]), 10 ** random.uniform(2, 3.5))
        for _ in range(150)
    ]
    # Four times finer, with stars half as wide as those of the science image.
    fine, width, size = 4, 0.7, (650, 1500)

    def tile(first, seed):
        y, x = (np.arange(first[i], first[i] + size[i]) / fine for i in (0, 1))
        image = np.random.default_rng(seed).normal(size=size) * 0.05
        for y0, x0, flux in stars:
            rows, columns = np.abs(y - y0) < 5, np.abs(x - x0) < 5
            light = star(y[rows, None] - y0, x[None, columns] - x0, width) / fine**2
            image[np.ix_(rows, columns)] += flux * light
        cards = {
            "CRPIX1": 179.0 * fine + 1 - first[1],
            "CRPIX2": 149.0 * fine + 1 - first[0],
            "CD1_1": -7e-5 / fine,
            "CD2_2": 7e-5 / fine,
        }
        text = "\n".join(f"{key:8}= {value}" for key, value in cards.items())
        kept = [card for card in header(0.0).split("\n") if card.split("=")[0].strip() not in cards]
        return image, np.full(size, 0.05**2), "\n".join([*kept, text])

    tiles = (tile(first, seed) for seed, first in enumerate([(-20, -30), (570, -30)]))
    image, variance = skydiff.mosaic(tiles, science.header, SHAPE)
    assert np.isfinite(image).all() and image.dtype == np.float32
    assert np.allclose(variance, (0.05 * fine) ** 2, rtol=1e-4)
    offsets = np.arange(25) - 12
    psf = star(offsets[:, None], offsets[None, :], np.hypot(width, 0.7))
    sigma = float(np.sqrt(np.median(variance)))
    sources = skydiff.find_sources(image, sigma, psf)
    reference = skydiff.Exposure(image, variance, psf, sigma, sources, science.header)
    d = skydiff.subtract(science, reference, device="cpu")
    assert abs(d.scale_at(150, 180) - 0.8) < 0.01
    y, x, flux = TRANSIENT
    found = skydiff.find_transients(d, science.psf)
    [match] = found[np.hypot(found["y"] - y, found["x"] - x) < 1]
    assert abs(match["flux"] - flux) < 4 * match["error"]
    assert d.residual(science.sources) < 0.05
    pulls = (d.image / np.sqrt(d.variance))[60:-60, 60:-60]
    assert abs(np.nanstd(pulls[np.abs(pulls) < 5]) - 1) < 0.05
