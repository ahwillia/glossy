"""The three-variable stimulus space: specular strength x albedo x bump scale, and the image of a point in it.
webapp/surface.js computes exactly the same thing (python/tests checks that they agree).

Variables, each with a box coordinate u in [-1, 1]:
  gloss   specular strength  ks(u) = ks_max * ((u + 1) / 2)^3                        0 ... 6
  albedo  diffuse albedo     rho(u) = (a0^(1/3) + (u + 1) / 2 * (a1^(1/3) - a0^(1/3)))^3   0.08 ... 0.6
  scale   magnification      m(u) = 2^((u + 1) / 2)                                 1 ... 2 (log spaced)
An experiment measures one plane (two variables in the box, the third fixed; webapp/stimulus.js: the plane option, FIXED).

Image of a point, from the high-resolution renders (python/render.py --hires: one period of the surface = 512
pixels, components D and S):
  1. a view of the surface: surface k, shifted by (dx, dy) source pixels (the surface is periodic, so this is an
     exactly rendered view of another patch (rotations and mirroring are not used: they change the apparent
     direction of the light);
  2. magnification m: display pixel (i, j) samples the source at its centre + ((j, i) - 127.5) * 2/m, averaging
     2 x 2 bilinear samples spread over the pixel's footprint (at m = 1 this is exactly a 2 x 2 box average);
     a surface scaled by m in all three dimensions renders as the image magnified m times (render.py
     check_magnification), so this is bump scale at fixed steepness;
  3. highlights "rotated" (incongruent): the specular image is turned 180 degrees about the aperture centre, so the
     highlights are those of the same surface but in the wrong places; the aperture maps onto itself, so the
     specular image's own pixel values are unchanged;
  4. L = min(1, E * (rho * D + ks * S)), the displayed luminance (fraction of display white).
"""
from __future__ import annotations

import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..")
N = 256                                     # displayed image size

SPACE = dict(
    version="glossy-3",          # 16 surfaces, no mirroring
    ks_max=6.0,
    albedo_min=0.08,
    albedo_max=0.60,
    scale_min=1.0,
    scale_max=2.0,
    white_point=0.9,        # the matte surface at albedo_max, m = 1, has its 99.5th percentile at this luminance
)
PLANES = {                                  # plane -> (x variable, y variable)
    "gloss_albedo": ("gloss", "albedo"),
    "gloss_scale": ("gloss", "scale"),
    "scale_albedo": ("scale", "albedo"),
}
LABELS = dict(gloss="specular strength $k_s$", albedo="albedo $\\rho$", scale="magnification $m$")


def ks_of(u, sp=SPACE):
    return sp["ks_max"] * ((np.asarray(u, float) + 1) / 2) ** 3


def albedo_of(u, sp=SPACE):
    a0, a1 = sp["albedo_min"] ** (1 / 3), sp["albedo_max"] ** (1 / 3)
    return (a0 + (np.asarray(u, float) + 1) / 2 * (a1 - a0)) ** 3


def scale_of(u, sp=SPACE):
    return sp["scale_min"] * (sp["scale_max"] / sp["scale_min"]) ** ((np.asarray(u, float) + 1) / 2)


def params(x, y, plane, fixed, sp=SPACE):
    """Box point (x, y) of a plane -> dict(ks, albedo, scale). `fixed` gives the box coordinate of every variable
    (those of the plane's two variables are ignored)."""
    u = dict(fixed)
    vx, vy = PLANES[plane]
    u[vx], u[vy] = x, y
    return dict(ks=float(ks_of(u["gloss"], sp)), albedo=float(albedo_of(u["albedo"], sp)),
                scale=float(scale_of(u["scale"], sp)))


def load_hires(folder=os.path.join(KIT, "renders", "hires")):
    files = sorted(glob.glob(os.path.join(folder, "surface_*.npz")))
    if not files:
        raise SystemExit(f"no renders in {folder}: run python/render.py --hires first")
    return [(os.path.basename(f), np.load(f)) for f in files]


def _bilinear(img, x, y):
    n = img.shape[0]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.astype(int) % n, y0.astype(int) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    return ((1 - fy) * ((1 - fx) * img[y0, x0] + fx * img[y0, x1])
            + fy * ((1 - fx) * img[y1, x0] + fx * img[y1, x1]))


def resample(img, m, dx=0, dy=0, n=N):
    """The displayed view (n x n) of a periodic source image at magnification m (see the module docstring)."""
    src = img.shape[0]
    step = (src / n) / m                     # source pixels per display pixel
    c = (n - 1) / 2
    j = (np.arange(n) - c) * step
    U, V = np.meshgrid(j, j)                 # U: across (columns), V: down (rows)
    cx, cy = (src - 1) / 2 + dx, (src - 1) / 2 + dy
    out = np.zeros((n, n))
    for ox in (-step / 4, step / 4):
        for oy in (-step / 4, step / 4):
            out += _bilinear(img, cx + U + ox, cy + V + oy)
    return out / 4


def components(r, m, view=None, highlights="congruent"):
    """Displayed D and S of render r for magnification m and view dict(dx, dy)."""
    v = {**dict(dx=0, dy=0), **(view or {})}
    D = resample(r["D"], m, v["dx"], v["dy"])
    S = resample(r["S"], m, v["dx"], v["dy"])
    if highlights == "rotated":
        S = S[::-1, ::-1]
    elif highlights != "congruent":
        raise ValueError(highlights)
    return D, S


def luminance(r, p, E, view=None, highlights="congruent"):
    D, S = components(r, p["scale"], view, highlights)
    return np.minimum(1.0, E * (p["albedo"] * D + p["ks"] * S))


def exposure(renders, sp=SPACE):
    p = np.median([np.percentile(resample(r["D"], 1.0), 99.5) for _, r in renders])
    return float(sp["white_point"] / (sp["albedo_max"] * p))
