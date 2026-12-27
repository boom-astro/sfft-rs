"""Writes python.npz, the answers of SFFT's Python engine (sfft.spaceflow, pull
request 52 of Roman-Supernova-PIT/sfft at c1d8e53) that tests/python.rs expects.

    python make.py <checkout of that branch>
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from sfft.spaceflow.subtract.core.basis import basis_design_matrix
from sfft.spaceflow.subtract.core.engine_cpu import SFFTEngine
from sfft.spaceflow.subtract.core.spec import (
    BackgroundSpec,
    BSplineBasis,
    KernelRegularization,
    KernelSpec,
    PolynomialBasis,
    SFFTSpec,
)

HW = 2
SHAPE = (48, 60)
# [y, x] in pixels, the first pixel at 0.
POSITIONS = np.array([[3.0, 50.0], [23.5, 29.5], [40.0, 7.0]])

rng = np.random.default_rng(1)
y, x = np.mgrid[: SHAPE[0], : SHAPE[1]].astype(float)
reference = np.zeros(SHAPE)
science = np.zeros(SHAPE)
for _ in range(60):
    y0, x0 = rng.uniform(4, SHAPE[0] - 5), rng.uniform(4, SHAPE[1] - 5)
    flux = 10 ** rng.uniform(1, 3)
    for image, sigma, scale in (
        (reference, 1.0, 1.0),
        (science, 1.15 + 0.002 * x0, 0.8 + 0.002 * y0),
    ):
        r2 = (x - x0) ** 2 + (y - y0) ** 2
        image += scale * flux * np.exp(-r2 / 2 / sigma**2) / sigma**2
reference += rng.normal(0, 1, SHAPE)
science += rng.normal(0, 1.5, SHAPE) + 0.05 * x - 0.02 * y
variance = 2.0 + 0.01 * np.abs(science)
correlation = np.array([[0.05, 0.2, 0.05], [0.2, 1.0, 0.2], [0.05, 0.2, 0.05]])
weights = 1 / variance
weights[rng.random(SHAPE) < 0.05] = 0
weights[20:30, 15:22] = 0

poly = PolynomialBasis
spline = BSplineBasis(2, (20.0,), (18.0, 41.0))
# SFFT counts pixels from 1.
positions = tuple(map(tuple, POSITIONS + 1))
CASES = {
    "constant": dict(kernel=poly(2), background=poly(1)),
    "with_kernel": dict(kernel=poly(2), background=poly(2), scaling="ENTANGLED"),
    "varying": dict(
        kernel=poly(2), background=poly(0), scaling="SEPARATE-VARYING", scaling_basis=poly(1)
    ),
    "spline": dict(kernel=spline, background=BSplineBasis(1, (), (30.0,))),
    "spline_varying": dict(
        kernel=spline, background=poly(1), scaling="SEPARATE-VARYING", scaling_basis=poly(1)
    ),
    "smooth": dict(
        kernel=poly(1),
        background=poly(1),
        regularization=KernelRegularization(30.0, positions, (1.0, 2.0, 0.5), True),
    ),
    "smooth_varying": dict(
        kernel=poly(2),
        background=poly(1),
        scaling="SEPARATE-VARYING",
        scaling_basis=poly(1),
        regularization=KernelRegularization(30.0, positions, None, False),
    ),
}


def spec(shape, kernel, background, scaling="SEPARATE-CONSTANT", **rest):
    return SFFTSpec(
        shape=shape,
        kernel=KernelSpec(HW, kernel),
        background=BackgroundSpec(background),
        scaling=scaling,
        **rest,
    )


def scale_functional(s, position):
    """The vector whose product with the solution is the flux scale."""
    c = (np.asarray(position) + 1) / s.shape
    basis = {
        "ENTANGLED": s.kernel.basis,
        "SEPARATE-CONSTANT": None,
        "SEPARATE-VARYING": s.scaling_basis,
    }[s.scaling]
    t = np.zeros(s.NEQ)
    center = s.Fab // 2
    if basis is None:
        t[center] = 1
    else:
        terms = basis_design_matrix(basis, c[:1], c[1:], s.shape)[:, 0]
        t[np.arange(len(terms)) * s.Fab + center] = terms
    return t / np.prod(s.shape)


def kernel_at(s, solution, position):
    c = (np.asarray(position) + 1) / s.shape
    terms = basis_design_matrix(s.kernel.basis, c[:1], c[1:], s.shape)[:, 0]
    kernel = terms @ solution.a_ijab.reshape(s.Fij, s.Fab) / np.prod(s.shape)
    center = s.Fab // 2
    kernel[center] = 0
    kernel[center] = scale_functional(s, position) @ solution.full - kernel.sum()
    return kernel.reshape(s.kernel.L0, s.kernel.L1)


out = dict(
    reference=reference,
    science=science,
    variance=variance,
    correlation=correlation,
    weights=weights,
    positions=POSITIONS,
)
for name, case in CASES.items():
    s = spec(SHAPE, **case)
    engine = SFFTEngine(s, threads=2)
    tvecs = {str(i): scale_functional(s, p) for i, p in enumerate(POSITIONS)}
    solution = engine.solve(
        reference, science, unc=dict(tvecs=tvecs, V=variance, acf=correlation)
    )
    out[f"{name}_kernels"] = np.array([kernel_at(s, solution, p) for p in POSITIONS])
    out[f"{name}_errors"] = np.sqrt([solution.tvar[k] for k in tvecs])
    out[f"{name}_difference"] = engine.subtract(reference, science, solution)

# The weighted fit, with a border that keeps the periodic edges apart. The
# penalty is relative to the mean over the grid there, to the mean weight here.
grid = (54, 64)
STRENGTH = 5.0


def embed(image):
    padded = np.zeros(grid)
    padded[: SHAPE[0], : SHAPE[1]] = image
    return padded


for name, strength in (("weighted", None), ("weighted_smooth", STRENGTH)):
    regularization = None
    if strength:
        lam = strength * weights.sum() / np.prod(grid)
        regularization = KernelRegularization(lam, positions, None, True)
    s = spec(grid, poly(1), poly(1), regularization=regularization)
    engine = SFFTEngine(s, threads=2)
    solution = engine.solve_weighted(
        embed(reference), embed(science), embed(weights), tol=1e-13, maxit=2000
    )
    out[f"{name}_kernels"] = np.array([kernel_at(s, solution, p) for p in POSITIONS])
    out[f"{name}_difference"] = engine.subtract(embed(reference), embed(science), solution)[
        : SHAPE[0], : SHAPE[1]
    ]

np.savez_compressed(Path(__file__).with_name("python.npz"), **out)
