"""Physically based rendering of the bumpy surfaces with Mitsuba 3.

Each surface (a random height map) is rendered under an HDR environment map, giving two luminance images:

  D = diffuse component only  (rough plastic, diffuse reflectance 1, specular reflectance 0)
  S = specular component only (rough plastic, diffuse reflectance 0, specular reflectance 1)

Both come from ONE render: the environment map is first converted to its luminance (equal R, G, B), and the
material has diffuse reflectance (1, 0, 0) and specular reflectance (0, 1, 0), so the red channel is D and the green
channel is S. Light transport is linear in each colour channel, so this is exact (`check_one_pass` compares it with
separate renders).

With direct lighting only (max_depth = 2: camera -> surface -> environment, with self-shadowing but no light
bouncing between bumps), the rendered radiance is exactly linear in the two reflectances, so any stimulus is

  L(albedo, ks) = albedo * D + ks * S

which the web app computes for any continuous (albedo, ks). `check_linearity` verifies this numerically.

Geometry: the height map is periodic, so the mesh covers 1.5 periods around the viewed patch (no edges in view,
and shadows cast from outside the patch are correct). Camera: orthographic, head-on, one pixel per height-map
sample. Luminance: Y = 0.2126 R + 0.7152 G + 0.0722 B of the environment map (with a grey material, the luminance of
a colour render equals the render under the luminance-only map).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..")

SETTINGS = dict(
    n=256,                    # image size (pixels) = height-map samples across the patch
    height_beta=2.5,          # amplitude spectrum ~ f^-beta ...
    height_fmin=0.016,        # ... between fmin and fmax cycles/pixel (smooth, so highlights are coherent)
    height_fmax=0.08,
    bump=16.0,                # height scale: z = bump * h (h has SD 1), in pixel units (RMS slope about 1.5)
    margin=64,                # extra mesh around the viewed patch (pixels), from the periodic height map
    roughness=0.08,           # GGX alpha of the specular lobe
    int_ior=1.49,             # plastic (Fresnel reflectance about 4% at normal incidence)
    envmap="studio_small_09_1k.hdr",
    env_rotation_deg=0.0,     # rotation of the environment about the vertical axis
    spp=1024,                 # samples per pixel per pass
    passes=4,                 # passes averaged (independent seeds): 4 x 1024 samples per pixel (pilot quality)
)

# High-resolution surfaces for the three-variable space (specular strength x albedo x bump scale). One period of the
# surface is 512 pixels with the same shape as above at twice the size (frequencies halved, heights doubled, so the
# slopes are unchanged); the app resamples it to any magnification m in [1, 2] (m = 1: 2 source pixels per display
# pixel, the bumps as in SETTINGS). Many more samples, so that render noise is far below the visible texture even at
# m = 2 (where source pixels are shown nearly one to one).
SETTINGS_HI = dict(SETTINGS, n=512, height_fmin=0.008, height_fmax=0.04, bump=32.0, margin=128, spp=1024, passes=16)

Y_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])


def set_variant():
    import mitsuba as mi
    for v in ("metal_ad_rgb", "scalar_rgb"):
        try:
            mi.set_variant(v)
            return v
        except Exception:     # noqa: BLE001 - try the next backend
            continue
    raise RuntimeError("no usable Mitsuba variant")


def height(seed, s=SETTINGS):
    """Unit-SD periodic height map, Gaussian noise filtered to amplitude ~ f^-beta in [fmin, fmax]."""
    n = s["n"]
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n)
    F = np.hypot(*np.meshgrid(f, f))
    A = np.zeros_like(F)
    ok = (F > s["height_fmin"]) & (F < s["height_fmax"])
    A[ok] = F[ok] ** -s["height_beta"]
    h = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * A))
    h -= h.mean()
    return h / h.std()


def mesh(h, s=SETTINGS):
    """Triangle mesh of z = bump * h over the patch plus a margin (periodic). The patch spans x, y in [-n/2, n/2];
    image row 0 is at the top (+y)."""
    import mitsuba as mi
    n, m = s["n"], s["margin"]
    idx = np.arange(-m, n + m + 1)                      # sample indices, wrapping periodically
    H = h[np.ix_(idx % n, idx % n)] * s["bump"]
    k = idx.size
    # sample (row r, col c) sits at the centre of pixel (r, c): x = c + 0.5 - n/2, y = n/2 - (r + 0.5)
    xs = idx + 0.5 - n / 2
    ys = n / 2 - (idx + 0.5)
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X.ravel(), Y.ravel(), H.ravel()], 1).astype(np.float32)
    a = (np.arange(k - 1)[:, None] * k + np.arange(k - 1)[None, :]).ravel()
    F = np.concatenate([np.stack([a, a + k, a + 1], 1), np.stack([a + 1, a + k, a + k + 1], 1)]).astype(np.uint32)
    me = mi.Mesh("surface", V.shape[0], F.shape[0], has_vertex_normals=False)
    p = mi.traverse(me)
    p["vertex_positions"] = mi.Float(V.ravel())
    p["faces"] = mi.UInt32(F.ravel())
    p.update()
    return me


_PLY_CACHE = {}


def _ply_path(h, s=SETTINGS):
    """Write the surface mesh to a PLY file once per height map (keyed by its bytes)."""
    import hashlib
    import tempfile
    key = hashlib.sha1(h.tobytes() + json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]
    if key not in _PLY_CACHE:
        path = os.path.join(tempfile.gettempdir(), f"mitsuba_surface_{key}.ply")
        if not os.path.exists(path):
            mesh(h, s).write_ply(path)
        _PLY_CACHE[key] = path
    return _PLY_CACHE[key]


def luminance_envmap(s=SETTINGS):
    """Path of a copy of the environment map with R = G = B = its luminance (written once, next to the original)."""
    import mitsuba as mi
    src = os.path.join(KIT, "envmaps", s["envmap"])
    dst = os.path.splitext(src)[0] + "_luminance.exr"
    if not os.path.exists(dst):
        rgb = np.array(mi.Bitmap(src), dtype=np.float32)[..., :3]
        Y = (rgb @ Y_WEIGHTS.astype(np.float32))[..., None]
        mi.Bitmap(np.ascontiguousarray(np.repeat(Y, 3, axis=2))).write(dst)
    return dst


def scene(h, diffuse, specular, s=SETTINGS):
    """`diffuse` and `specular` are reflectances: a number (grey) or an RGB triple."""
    import mitsuba as mi
    n = s["n"]
    top = 10 * s["bump"] + 50
    return mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 2, "hide_emitters": True},
        "sensor": {"type": "orthographic",
                   "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, top], target=[0, 0, 0], up=[0, 1, 0])
                   @ mi.ScalarTransform4f().scale([n / 2, n / 2, 1]),
                   "film": {"type": "hdrfilm", "width": n, "height": n, "rfilter": {"type": "box"},
                            "pixel_format": "rgb"},
                   "sampler": {"type": "independent", "sample_count": s["spp"]}},
        # the environment's up axis (+y in Mitsuba) is the image's up direction: the surface is a wall viewed
        # head-on, lit by the room in front of it
        # env_tilt_deg (optional) tilts the environment about the image's horizontal axis (light higher or lower)
        "env": {"type": "envmap", "filename": luminance_envmap(s),
                "to_world": mi.ScalarTransform4f().rotate([1, 0, 0], s.get("env_tilt_deg", 0.0))
                @ mi.ScalarTransform4f().rotate([0, 1, 0], s["env_rotation_deg"])},
        # geom_scale (optional, for check_magnification) scales the whole surface, heights included
        "surface": {"type": "ply", "filename": _ply_path(h, s), "face_normals": True,
                    "to_world": mi.ScalarTransform4f().scale(s.get("geom_scale", 1.0)),
                    # s["bsdf"] (optional) replaces the plastic, e.g. a rough metal
                    "bsdf": s.get("bsdf") or {"type": "roughplastic", "distribution": "ggx", "alpha": s["roughness"],
                                              "int_ior": s["int_ior"], "nonlinear": False,
                                              "diffuse_reflectance": {"type": "rgb", "value": _rgb(diffuse)},
                                              "specular_reflectance": {"type": "rgb", "value": _rgb(specular)}}},
    })


def _rgb(v):
    return [float(c) for c in v] if np.ndim(v) else [float(v)] * 3


def render(h, diffuse, specular, seed=0, s=SETTINGS, passes=None):
    """Linear-RGB image (n, n, 3) and its luminance: the average of `passes` independent renders."""
    import mitsuba as mi
    sc = scene(h, diffuse, specular, s)
    k = passes or s.get("passes", 1)
    img = sum(np.array(mi.render(sc, seed=seed * 1000 + p)) for p in range(k)) / k
    return img, img @ Y_WEIGHTS


def components(seed, s=SETTINGS, render_seed=0):
    """Diffuse-only and specular-only luminance of surface `seed`, from one render (red = D, green = S)."""
    img, _ = render(height(seed, s), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), render_seed, s)
    return img[..., 0].astype(np.float32), img[..., 1].astype(np.float32)


def check_one_pass(seed=1, s=SETTINGS):
    """The one-render components against separate grey renders (independent noise): relative mean difference and
    RMS difference, against the RMS difference expected from noise alone (two independent grey renders)."""
    h = height(seed, s)
    D1, S1 = components(seed, s, render_seed=20)
    D2, S2 = render(h, 1.0, 0.0, 21, s)[1], render(h, 0.0, 1.0, 22, s)[1]
    D3, S3 = render(h, 1.0, 0.0, 23, s)[1], render(h, 0.0, 1.0, 24, s)[1]
    rel = lambda a, b, ref: float(np.sqrt(((a - b) ** 2).mean()) / ref.mean())
    return dict(D_mean_diff=float(D1.mean() / D2.mean() - 1), S_mean_diff=float(S1.mean() / S2.mean() - 1),
                D_rms=rel(D1, D2, D2), D_rms_noise=rel(D2, D3, D2), S_rms=rel(S1, S2, S2), S_rms_noise=rel(S2, S3, S2))


def check_linearity(seed=1, s=SETTINGS, pairs=((0.3, 0.5), (0.7, 1.0))):
    """Render combined materials directly and compare with albedo * D + ks * S. Monte Carlo noise differs between
    the renders, so the comparison is against the noise level: two independent renders of the same material."""
    h = height(seed, s)
    D = render(h, 1.0, 0.0, 10, s)[1]
    S = render(h, 0.0, 1.0, 11, s)[1]
    out = []
    for a, k in pairs:
        direct = render(h, a, k, 12, s)[1]
        again = render(h, a, k, 13, s)[1]
        pred = a * D + k * S
        scale = direct.mean()
        out.append(dict(albedo=a, ks=k,
                        mean_bias=float((direct.mean() - pred.mean()) / scale),
                        rms_vs_prediction=float(np.sqrt(((direct - pred) ** 2).mean()) / scale),
                        rms_render_noise=float(np.sqrt(((direct - again) ** 2).mean() / 2) / scale)))
    return out


def check_magnification(seed=1, s=SETTINGS, k=2):
    """Bump scale as magnification: a surface scaled by k in all three dimensions has the same slopes, and with an
    orthographic camera and distant lighting its image should be the original image magnified k times. Render the
    surface scaled by k, shrink the image by k (box average), and compare with the central 1/k of the unscaled render;
    the reference is the difference between two independent unscaled renders (noise alone)."""
    h = height(seed, s)
    n, c = s["n"], s["n"] // 2
    big = dict(s, geom_scale=float(k))
    out = {}
    for name, (diff, spec) in dict(D=(1.0, 0.0), S=(0.0, 1.0)).items():
        A1 = render(h, diff, spec, 30, s)[1]
        A2 = render(h, diff, spec, 31, s)[1]
        B = render(h, diff, spec, 32, big)[1]
        Bs = B.reshape(n // k, k, n // k, k).mean((1, 3))
        crop = lambda A: A[c - n // (2 * k):c + n // (2 * k), c - n // (2 * k):c + n // (2 * k)]
        ref = crop(A1).mean()
        out[name] = dict(mean_diff=float(Bs.mean() / ref - 1),
                         rms_vs_magnified=float(np.sqrt(((Bs - crop(A1)) ** 2).mean()) / ref),
                         rms_noise=float(np.sqrt(((crop(A2) - crop(A1)) ** 2).mean()) / ref),
                         corr=float(np.corrcoef(Bs.ravel(), crop(A1).ravel())[0, 1]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surfaces", type=int, default=16, help="number of random surfaces (seeds first..N)")
    ap.add_argument("--first", type=int, default=1, help="first seed to render (to add surfaces to an existing set)")
    ap.add_argument("--out", default=os.path.join(KIT, "renders"))
    ap.add_argument("--spp", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="only run the linearity check")
    ap.add_argument("--check-magnification", action="store_true")
    ap.add_argument("--hires", action="store_true",
                    help="render the high-resolution surfaces (SETTINGS_HI) into renders/hires/")
    a = ap.parse_args()
    s = dict(SETTINGS_HI if a.hires else SETTINGS)
    if a.hires and a.out == os.path.join(KIT, "renders"):
        a.out = os.path.join(KIT, "renders", "hires")
    if a.spp:
        s["spp"] = a.spp
    print("variant:", set_variant())
    if a.check_magnification:
        res = check_magnification(s=dict(SETTINGS, passes=8))
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "magnification.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    if a.check:
        res = dict(settings=s, results=check_linearity(s=s), one_pass=check_one_pass(s=s))
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "linearity.json"), "w"), indent=1)
        print(json.dumps(dict(linearity=res["results"], one_pass=res["one_pass"]), indent=1))
        return
    os.makedirs(a.out, exist_ok=True)
    for seed in range(a.first, a.surfaces + 1):
        t = time.time()
        D, S = components(seed, s)
        np.savez_compressed(os.path.join(a.out, f"surface_{seed:03d}.npz"), D=D, S=S)
        print(f"surface {seed}: {time.time() - t:.1f} s; D mean {D.mean():.3f}, S mean {S.mean():.3f}, S max {S.max():.2f}")
    json.dump(s, open(os.path.join(a.out, "settings.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
