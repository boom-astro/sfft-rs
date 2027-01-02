"""Trains the model that tells real changes from false ones.

    python train.py JOBS PACKS MODEL.json [--stars JOBS PACKS] [--variables FILE] [--test 7,9]
                    [--false FILE] [--pixel 0.11] [--threshold 0.3] [--comets 0]
                    [--again 0.1] [--stretch 1]

JOBS holds the jobs of images with sources added to them, and PACKS what `skydiff-alerts
measure --model none` made of them. Sources that were added are real, and all else is
false, but counts little if another exposure of the visit has it too. Those of --stars
have changes of their stars instead, of which only what was added is used. --variables
has a right ascension and a declination on each line, of stars that are known to vary or
that several visits show to do so: what is found there is not used. --false has the name
of an image, a right ascension and a declination on each line, of what is known to be
false, such as the spikes of a star that turn with the telescope. With --test,
detectors are left out of the training and the shares found in them are printed.
--pixel is the width of a pixel in arcseconds, 1.01 for ZTF and 0.263 for DECam, and
--threshold the score from which on a detection is taken to be real. --comets is the least
score of what looks like a comet, 0.9 for ZTF. --again is the weight of what another
exposure of the visit has too, small where that can be a real change, and --stretch
multiplies the logarithm of all odds.

Decision trees learn from the features. A small network learns from the cutouts and the
features, and is written beside the trees as MODEL.net. Needs numpy, scipy, xgboost and
torch, and a GPU.
"""

import argparse
import json
import math
import struct
import subprocess
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from scipy.spatial import cKDTree
from torch import nn

SETTINGS = {
    "objective": "binary:logistic",
    "max_depth": 6,
    "eta": 0.08,
    "subsample": 0.7,
    "colsample_bytree": 0.6,
    "min_child_weight": 5,
    "reg_lambda": 2,
    "seed": 1,
}
TREES = 400
# Those that the trees find less likely are not looked at by the network.
LEAST = 0.02
# In a crowded field an image can have very many false candidates.
MOST = 4000
# A source that was added is not used if its flux is wrong by more than both of these, in
# units of its error and of the flux.
OFF = (5, 0.5)
# What is known to be false counts more, as there is little of it.
KNOWN = 2.0
# In units of the depth of an image.
FLUXES = ((5, 10), (10, 30), (30, math.inf))
PLACES = ("anywhere", "on light", "on centers")

SIDE = 63
# What missing pixels of cutouts are, and how the others were written.
MISSING, FINE = -32768, 50
SCALE = 2.5
# Of each image, the network sees the false candidates that the trees find the likeliest,
# others, and some that other exposures have too.
LIKELY, OTHERS, AGAIN = 600, 600, 200
EPOCHS, BATCH, RATE = 14, 512, 1e-3
# The part of the network in the score.
SHARE = 0.4


def run(*arguments):
    return subprocess.run(["skydiff-alerts", *arguments], check=True, capture_output=True).stdout


class Measured:
    """The candidates of an image, and which of them were added."""

    def __init__(self, job, pack, variables, pixel, false=()):
        header = json.loads(run("show", str(pack)))
        candidates = header["candidates"]
        name = header["name"].split("_")
        # The pixels of NIRCam's long wavelengths are twice as wide.
        self.pack, self.pixel = pack, pixel / 3600 * (2 if name[-1].endswith("long") else 1)
        with open(pack, "rb") as file:
            self.shown = places(file)[1] > 0
        self.detector = header["detector"]
        if name[0] == "ztf":
            self.program, self.visit = name[2], (name[2], self.detector, name[3])
        elif name[0] == "c4d":
            self.program, self.visit = name[1], (name[1], self.detector)
        elif name[0].startswith("jw"):
            self.program, self.visit = name[0][2:7], (name[0], name[1], self.detector)
        else:
            self.program, self.visit = name[0][:5], (name[0], self.detector)
        self.name, self.band, self.depth = header["name"], header["band"], header["depth"]
        self.fakes = json.loads(Path(job).read_text())["fakes"]
        features = [[np.nan if v is None else v for v in c["features"]] for c in candidates]
        self.features = np.array(features, np.float32)
        self.sky = np.array([c["sky"] for c in candidates])
        self.flux = np.array([c["flux"] for c in candidates])
        at = np.array([c["at"] for c in candidates])

        added = np.array([fake["sky"] for fake in self.fakes])
        distance = self.distance(added)
        self.near = (distance < 6).any(axis=1)
        self.stars = False
        self.which = np.full(len(candidates), -1)
        for i, fake in enumerate(self.fakes):
            k = distance[:, i].argmin()
            if distance[k, i] < 1 and self.flux[k] * fake["flux"] > 0:
                self.which[k] = i
        # Something else is there too, such as a cosmic ray, if the flux is far from it.
        added_flux = np.array([fake["flux"] for fake in self.fakes])[self.which]
        error = np.array([c["error"] for c in candidates])
        off = np.abs(self.flux - added_flux)
        self.which[(off > OFF[0] * error) & (off > OFF[1] * np.abs(added_flux))] = -1
        self.real = self.which >= 0

        # A smooth map from the sky to pixels tells which of them are on the detector.
        terms = self.terms(self.sky)
        pixels = self.terms(added) @ np.linalg.lstsq(terms, at, rcond=None)[0]
        self.inside = ((pixels > 8) & (pixels < np.array(header["plate"]["shape"]) - 8)).all(axis=1)
        self.seen = np.zeros(len(candidates), bool)
        if variables is not None:
            close = 2 * math.sin(math.radians(2.3 * self.pixel) / 2)
            far, _ = variables.query(unit(self.sky), distance_upper_bound=close)
            self.near |= np.isfinite(far)
        self.known = np.zeros(len(candidates), bool)
        if false:
            self.known = (self.distance(np.array(false)) < 1.5).any(axis=1) & ~self.real

    def distance(self, sky):
        """In pixels, from each candidate."""
        shrink = math.cos(math.radians(self.sky[0, 1]))
        ra = (self.sky[:, None, 0] - sky[None, :, 0]) * shrink
        return np.hypot(ra, self.sky[:, None, 1] - sky[None, :, 1]) / self.pixel

    def terms(self, sky):
        u, v = ((sky - self.sky.mean(axis=0)) * 100).T
        return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])

    def look(self, other):
        """Notes which candidates another exposure has too."""
        order = other.sky[:, 1].argsort()
        reach = [[-self.pixel], [self.pixel]]
        first, last = np.searchsorted(other.sky[order, 1], self.sky[:, 1] + reach)
        shrink = math.cos(math.radians(self.sky[0, 1]))
        near, ratio = np.full(len(self.flux), np.inf), np.zeros(len(self.flux))
        for step in range((last - first).max()):
            k = order[np.minimum(first + step, len(order) - 1)]
            away = np.hypot(*((other.sky[k] - self.sky) * [shrink, 1]).T) / self.pixel
            closer = (first + step < last) & (away < near)
            near[closer], ratio[closer] = away[closer], (other.flux[k] / self.flux)[closer]
        self.seen |= (near < 1) & (ratio > 0.6) & (ratio < 1.6)


def unit(sky):
    ra, dec = np.radians(sky).T
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def table(images, again):
    random = np.random.default_rng(1)
    features, real, weights = [], [], []
    for image in images:
        false = ~(image.real | image.near | image.known)
        some = [np.flatnonzero(image.real), np.flatnonzero(image.known)]
        weight = [np.ones(len(some[0])), np.full(len(some[1]), KNOWN)]
        kinds = ((~image.seen, MOST, 1.0), (image.seen, MOST // 4, again))
        for kind, most, each in () if image.stars else kinds:
            kind = random.permutation(np.flatnonzero(false & kind))
            some.append(kind[:most])
            share = len(kind) / most if most == MOST else 1.0
            weight.append(np.full(len(some[-1]), each * np.clip(share, 1.0, 3.0)))
        some = np.concatenate(some)
        features.append(image.features[some])
        real.append(image.real[some])
        weights.append(np.concatenate(weight))
    return [np.concatenate(part) for part in (features, real, weights)]


def places(file):
    """Where the cutouts of each candidate are in a file, and their sizes, 0 without any."""
    assert file.read(8) == b"SFFTALR2"
    (size,) = struct.unpack("<Q", file.read(8))
    front = json.loads(zlib.decompress(file.read(size), -15))
    sizes = np.array(front["cutouts"], int)
    start = 16 + size + front["header"] + sum(front["tiles"])
    return start + sizes.cumsum() - sizes, sizes


def cutouts(path, some):
    """Those of some candidates, as they are in the file."""
    out = np.full((len(some), 3, SIDE, SIDE), MISSING, np.int16)
    with open(path, "rb") as file:
        starts, sizes = places(file)
        for k, i in enumerate(some):
            if sizes[i]:
                file.seek(starts[i])
                values = zlib.decompress(file.read(sizes[i]), -15)
                out[k] = np.frombuffer(values, "<i2").reshape(3, SIDE, SIDE)
    return out


def shaped(features):
    """Features as the network takes them."""
    missing = ~np.isfinite(features)
    values = np.where(missing, 0, np.sign(features) * np.log1p(np.abs(features)))
    return np.column_stack([values, missing.any(axis=1)]).astype(np.float32)


def examples(image, likely, weight):
    """What the network learns from in an image: cutouts, features, truth and weights."""
    random = np.random.default_rng(zlib.crc32(str(image.pack).encode()))
    some = [np.flatnonzero(kind & image.shown) for kind in (image.real, image.known)]
    weights = [np.ones(len(some[0])), np.full(len(some[1]), KNOWN)]
    if not image.stars:
        false = ~(image.real | image.near | image.known) & image.shown
        new = np.flatnonzero(false & ~image.seen)
        new = new[np.argsort(-likely[new])]
        others = random.permutation(new[LIKELY:])
        again = random.permutation(np.flatnonzero(false & image.seen))
        for kind, most, each in (
            (new[:LIKELY], LIKELY, 1),
            (others, OTHERS, 1),
            (again, AGAIN, weight),
        ):
            some.append(kind[:most])
            weights.append(np.full(len(some[-1]), each * min(max(len(kind) / most, 1), 3)))
    some = np.concatenate(some)
    real = image.real[some].astype(np.float32)
    weights = np.concatenate(weights).astype(np.float32)
    return cutouts(image.pack, some), shaped(image.features[some]), real, weights


class Network(nn.Module):
    def __init__(self, features):
        super().__init__()

        def layer(before, after):
            convolution = nn.Conv2d(before, after, 3, padding=1, bias=False)
            return [convolution, nn.BatchNorm2d(after), nn.SiLU()]

        self.convolutions = nn.Sequential(
            *layer(3, 32), *layer(32, 32), nn.MaxPool2d(2),
            *layer(32, 64), *layer(64, 64), nn.MaxPool2d(2),
            *layer(64, 128), *layer(128, 128), nn.MaxPool2d(2),
            *layer(128, 192),
        )  # fmt: skip
        self.scale = nn.BatchNorm1d(features)
        self.features = nn.Sequential(
            nn.Linear(features, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU()
        )
        self.last = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(2 * 192 + 128, 128), nn.SiLU(), nn.Linear(128, 1)
        )

    def forward(self, cut, features):
        light = (cut / (FINE * SCALE)).masked_fill(cut == MISSING, 0)
        x = self.convolutions(light)
        middle = x[:, :, x.shape[2] // 2, x.shape[3] // 2]
        known = self.features(self.scale(features))
        return self.last(torch.cat([x.mean((2, 3)), middle, known], 1))[:, 0]


def learn(images, trees, names, again):
    torch.manual_seed(1)
    random = np.random.default_rng(1)
    likely = [trees.predict(xgb.DMatrix(i.features, feature_names=names)) for i in images]
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(examples, images, likely, [again] * len(images)))
    cut, features, real, weights = (
        torch.from_numpy(np.concatenate(part)).cuda() for part in zip(*parts)
    )
    del parts
    print(f"the network learns from {len(real)} candidates")
    network = Network(features.shape[1]).cuda()
    steady = torch.optim.swa_utils.AveragedModel(
        network, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True
    )
    steps = EPOCHS * (len(real) // BATCH)
    optimizer = torch.optim.AdamW(network.parameters(), RATE, betas=(0.9, 0.99), weight_decay=0.05)
    rates = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: min(1, (k + 1) / 300) * (1 + math.cos(math.pi * k / steps)) / 2
    )
    for _ in range(EPOCHS):
        order = torch.randperm(len(real), device="cuda")
        for some in order[: len(real) // BATCH * BATCH].view(-1, BATCH):
            # The sky has no up or down.
            x = torch.rot90(cut[some].float(), int(random.integers(4)), (2, 3))
            x = x.flip(3) if random.random() < 0.5 else x
            with torch.autocast("cuda", torch.bfloat16):
                odds = network(x, features[some])
            loss = nn.functional.binary_cross_entropy_with_logits(
                odds.float(), real[some], weights[some], reduction="sum"
            )
            optimizer.zero_grad()
            (loss / weights[some].sum()).backward()
            nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            rates.step()
            steady.update_parameters(network)
    return steady.module.eval()


def look(network, image, some):
    """The logarithm of the odds of some candidates."""
    odds = []
    for few in np.array_split(some, len(some) // 1000 + 1):
        cut = torch.from_numpy(cutouts(image.pack, few)).cuda().float()
        with torch.no_grad():
            odds.append(network(cut, torch.from_numpy(shaped(image.features[few])).cuda()).cpu())
    return torch.cat(odds).numpy()


def score(trees, network, image, names, stretch):
    odds = trees.predict(xgb.DMatrix(image.features, feature_names=names), output_margin=True)
    likely = np.flatnonzero((odds * stretch > math.log(LEAST / (1 - LEAST))) & image.shown)
    if len(likely):
        odds[likely] += SHARE * (look(network, image, likely) - odds[likely])
    return 1 / (1 + np.exp(-odds * stretch))


def fit(images, names, again):
    features, real, weights = table(images, again)
    print(f"{len(images)} images, {len(real)} candidates, {real.sum()} of them added")
    data = xgb.DMatrix(features, real, weight=weights, feature_names=names)
    return xgb.train(SETTINGS, data, TREES)


def test(trees, network, images, names, threshold, stretch):
    for kind in sorted({(i.program, i.band) for i in images}):
        some = [i for i in images if (i.program, i.band) == kind]
        scores = [score(trees, network, i, names, stretch) for i in some]
        good = [score > threshold for score in scores]
        false = np.mean([(g & ~(i.near | i.seen)).sum() for g, i in zip(good, some)])
        print(f"{kind[1]} of {kind[0]}: {len(some)} images, {false:.1f} false in each")
        for place, label in enumerate(PLACES):
            shares = []
            for low, high in FLUXES:
                found = []
                for g, i in zip(good, some):
                    got = set(i.which[g])
                    for k in range(place, len(i.fakes), len(PLACES)):
                        if i.inside[k] and low <= abs(i.fakes[k]["flux"]) / i.depth < high:
                            found.append(k in got)
                shares.append(f"{np.mean(found):.2f}" if found else "-")
            print(f"  {label}: {', '.join(shares)}")


def save(model, names, path, threshold, comets, stretch):
    learner = json.loads(model.save_raw("json"))["learner"]
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        left, right = tree["left_children"], tree["right_children"]
        feature = [-1 if k < 0 else f for k, f in zip(left, tree["split_indices"])]
        value = [v * stretch if k < 0 else v for k, v in zip(left, tree["split_conditions"])]
        trees.append(
            {
                "feature": feature,
                "value": value,
                "left": [max(k, 0) for k in left],
                "right": [max(k, 0) for k in right],
                "missing_left": [bool(v) for v in tree["default_left"]],
            }
        )
    model = {
        "name": path.stem,
        "threshold": threshold,
        "features": names,
        "base": math.log(base / (1 - base)) * stretch,
        "share": SHARE,
        "comets": comets,
        "trees": trees,
    }
    path.write_text(json.dumps(model, separators=(",", ":")))


def save_network(network, path, stretch):
    """With the normalizations taken into the weights, as whole numbers of steps."""
    tables = []

    def put(values):
        values = np.atleast_2d(values)
        step = np.float32(np.abs(values).max() / 32767)
        tables.append(step.tobytes() + np.round(values / step).astype("<i2").tobytes())

    def numbers(*tensors):
        return [t.detach().double().cpu().numpy() for t in tensors]

    shapes = {"side": SIDE, "pools": [], "convolutions": [], "features": [], "last": []}
    layers = list(network.convolutions)
    for k, layer in enumerate(layers):
        if isinstance(layer, nn.MaxPool2d):
            shapes["pools"].append(len(shapes["convolutions"]) - 1)
        elif isinstance(layer, nn.Conv2d):
            norm = layers[k + 1]
            weight, scale, plus, mean, variance = numbers(
                layer.weight, norm.weight, norm.bias, norm.running_mean, norm.running_var
            )
            scale = scale / np.sqrt(variance + norm.eps)
            shapes["convolutions"].append([layer.in_channels, layer.out_channels])
            put(weight.reshape(len(weight), -1) * scale[:, None])
            put(plus - mean * scale)
    for name in ("features", "last"):
        for layer in getattr(network, name):
            if isinstance(layer, nn.Linear):
                shapes[name].append([layer.in_features, layer.out_features])
                for values in numbers(layer.weight, layer.bias):
                    put(values * stretch if layer is network.last[-1] else values)
    norm = network.scale
    scale, plus, mean, variance = numbers(
        norm.weight, norm.bias, norm.running_mean, norm.running_var
    )
    scale = scale / np.sqrt(variance + norm.eps)
    put(np.stack([scale, plus - mean * scale]))
    front = json.dumps(shapes, separators=(",", ":"))
    path.write_bytes(front.encode() + b"\n" + b"".join(tables))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jobs", type=Path)
    parser.add_argument("packs", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--stars", type=Path, nargs=2, metavar=("JOBS", "PACKS"))
    parser.add_argument("--variables", type=Path, help="places of known variable stars")
    parser.add_argument("--false", type=Path, help="images and places of false detections")
    parser.add_argument("--pixel", type=float, default=0.11, help="arcseconds")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--comets", type=float, default=0.0, help="least score of a comet")
    parser.add_argument("--again", type=float, default=0.1, help="weight of what is seen twice")
    parser.add_argument("--stretch", type=float, default=1.0, help="factor of the log odds")
    parser.add_argument("--test", default="", help="detectors, such as 7,9")
    options = parser.parse_args()

    names = run("features").decode().split()
    variables = options.variables and cKDTree(unit(np.loadtxt(options.variables)))
    false = {}
    for line in options.false.read_text().splitlines() if options.false else []:
        name, ra, dec = line.split()
        false.setdefault(name, []).append((float(ra), float(dec)))
    with ProcessPoolExecutor() as pool:

        def load(jobs, folder):
            packs = sorted(folder.glob("*.pack"))
            jobs = [jobs / f"{pack.stem}.json" for pack in packs]
            same = ([v] * len(packs) for v in (variables, options.pixel))
            known = [false.get(pack.stem, ()) for pack in packs]
            return list(pool.map(Measured, jobs, packs, *same, known))

        images = load(options.jobs, options.packs)
        stars = load(*options.stars) if options.stars else []
    for image in stars:
        image.stars = True
    visits = {}
    for image in images:
        visits.setdefault(image.visit, []).append(image)
    for exposures in visits.values():
        for image in exposures:
            for other in exposures:
                if other is not image:
                    image.look(other)

    held = [int(v) for v in options.test.split(",") if v]
    train = [i for i in images + stars if i.detector not in held]
    stretch = options.stretch
    trees = fit(train, names, options.again)
    network = learn(train, trees, names, options.again)
    save(trees, names, options.model, options.threshold, options.comets, stretch)
    save_network(network, options.model.with_suffix(".net"), stretch)
    if held:
        rest = [i for i in images if i.detector in held]
        test(trees, network, rest, names, options.threshold, stretch)


if __name__ == "__main__":
    main()
