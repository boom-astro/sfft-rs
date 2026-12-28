"""Trains the model that tells real changes from false ones.

    python train.py JOBS PACKS MODEL.json [--test 7,9]

JOBS holds the jobs of images with sources added to them, and PACKS what
`sfft-alerts measure` made of them. Sources that were added are real, and all else is
false, but counts little if another exposure of the visit has it too. With --test,
detectors are left out of the training and the shares found in them are printed. With
--with, the result is the mean with an earlier model, which keeps what that one learned
from other fields. Needs numpy and xgboost.
"""

import argparse
import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xgboost as xgb

PIXEL = 0.11 / 3600  # degrees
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
THRESHOLD = 0.3
# In a crowded field an image can have very many false candidates.
MOST = 4000
# What other exposures have too can be a real change, or the spikes of a star again.
SEEN = 0.1
# In units of the depth of an image.
FLUXES = ((5, 10), (10, 30), (30, math.inf))
PLACES = ("anywhere", "on light", "on centers")


def run(*arguments):
    return subprocess.run(["sfft-alerts", *arguments], check=True, capture_output=True).stdout


class Measured:
    """The candidates of an image, and which of them were added."""

    def __init__(self, job, pack):
        header = json.loads(run("show", str(pack)))
        candidates = header["candidates"]
        name = header["name"].split("_")
        self.program, self.visit, self.detector = name[0][:6], (name[0], name[2]), name[2][3:]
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
        self.which = np.full(len(candidates), -1)
        for i, fake in enumerate(self.fakes):
            k = distance[:, i].argmin()
            if distance[k, i] < 1 and self.flux[k] * fake["flux"] > 0:
                self.which[k] = i
        self.real = self.which >= 0

        # A smooth map from the sky to pixels tells which of them are on the detector.
        terms = self.terms(self.sky)
        pixels = self.terms(added) @ np.linalg.lstsq(terms, at, rcond=None)[0]
        self.inside = ((pixels > 8) & (pixels < 4080)).all(axis=1)
        self.seen = np.zeros(len(candidates), bool)

    def distance(self, sky):
        """In pixels, from each candidate."""
        shrink = math.cos(math.radians(self.sky[0, 1]))
        ra = (self.sky[:, None, 0] - sky[None, :, 0]) * shrink
        return np.hypot(ra, self.sky[:, None, 1] - sky[None, :, 1]) / PIXEL

    def terms(self, sky):
        u, v = ((sky - self.sky.mean(axis=0)) * 100).T
        return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])

    def look(self, other):
        """Notes which candidates another exposure has too."""
        order = other.sky[:, 1].argsort()
        first, last = np.searchsorted(other.sky[order, 1], self.sky[:, 1] + [[-PIXEL], [PIXEL]])
        shrink = math.cos(math.radians(self.sky[0, 1]))
        near, ratio = np.full(len(self.flux), np.inf), np.zeros(len(self.flux))
        for step in range((last - first).max()):
            k = order[np.minimum(first + step, len(order) - 1)]
            away = np.hypot(*((other.sky[k] - self.sky) * [shrink, 1]).T) / PIXEL
            closer = (first + step < last) & (away < near)
            near[closer], ratio[closer] = away[closer], (other.flux[k] / self.flux)[closer]
        self.seen |= (near < 1) & (ratio > 0.6) & (ratio < 1.6)


def table(images):
    random = np.random.default_rng(1)
    features, real, weights = [], [], []
    for image in images:
        false = ~(image.real | image.near)
        some = [np.flatnonzero(image.real)]
        weight = [np.ones(len(some[0]))]
        for kind, most, each in ((~image.seen, MOST, 1.0), (image.seen, MOST // 4, SEEN)):
            kind = random.permutation(np.flatnonzero(false & kind))
            some.append(kind[:most])
            share = len(kind) / most if each == 1.0 else 1.0
            weight.append(np.full(len(some[-1]), each * np.clip(share, 1.0, 3.0)))
        some = np.concatenate(some)
        features.append(image.features[some])
        real.append(image.real[some])
        weights.append(np.concatenate(weight))
    return [np.concatenate(part) for part in (features, real, weights)]


def fit(images, names):
    features, real, weights = table(images)
    print(f"{len(images)} images, {len(real)} candidates, {real.sum()} of them added")
    data = xgb.DMatrix(features, real, weight=weights, feature_names=names)
    return xgb.train(SETTINGS, data, TREES)


def test(model, images, names):
    for kind in sorted({(i.program, i.band) for i in images}):
        some = [i for i in images if (i.program, i.band) == kind]
        scores = [model.predict(xgb.DMatrix(i.features, feature_names=names)) for i in some]
        good = [score > THRESHOLD for score in scores]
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


def save(model, names, path, earlier=None):
    learner = json.loads(model.save_raw("json"))["learner"]
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        left, right = tree["left_children"], tree["right_children"]
        feature = [-1 if k < 0 else f for k, f in zip(left, tree["split_indices"])]
        trees.append(
            {
                "feature": feature,
                "value": tree["split_conditions"],
                "left": [max(k, 0) for k in left],
                "right": [max(k, 0) for k in right],
                "missing_left": [bool(v) for v in tree["default_left"]],
            }
        )
    model = {
        "name": path.stem,
        "threshold": THRESHOLD,
        "features": names,
        "base": math.log(base / (1 - base)),
        "trees": trees,
    }
    if earlier:
        assert earlier["features"] == names
        both = model["trees"] + earlier["trees"]
        for tree in both:
            leaves = zip(tree["value"], tree["feature"])
            tree["value"] = [v / 2 if f < 0 else v for v, f in leaves]
        model |= {"base": (model["base"] + earlier["base"]) / 2, "trees": both}
    path.write_text(json.dumps(model, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jobs", type=Path)
    parser.add_argument("packs", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--test", default="", help="detectors, such as 7,9")
    parser.add_argument("--with", type=Path, dest="earlier", help="an earlier model")
    options = parser.parse_args()

    names = run("features").decode().split()
    packs = sorted(options.packs.glob("*.pack"))
    jobs = [options.jobs / f"{pack.stem}.json" for pack in packs]
    with ProcessPoolExecutor() as pool:
        images = list(pool.map(Measured, jobs, packs))
    visits = {}
    for image in images:
        visits.setdefault(image.visit, []).append(image)
    for exposures in visits.values():
        for image in exposures:
            for other in exposures:
                if other is not image:
                    image.look(other)

    held = [int(v) for v in options.test.split(",") if v]
    if held:
        train = [i for i in images if int(i.detector) not in held]
        test(fit(train, names), [i for i in images if int(i.detector) in held], names)
    earlier = json.loads(options.earlier.read_text()) if options.earlier else None
    save(fit(images, names), names, options.model, earlier)


if __name__ == "__main__":
    main()
