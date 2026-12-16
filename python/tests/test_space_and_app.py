"""Tests: the web app's images match python/space.py, and the app's views follow config.js.

    python -m pytest python/tests
Uses small synthetic "renders" (random periodic images), so it does not need the real renders.
"""
from __future__ import annotations

import base64
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, ".."))
import space as V  # noqa: E402

MiniRacer = pytest.importorskip("py_mini_racer").MiniRacer
SRC, NDISP = 64, 32
STUBS = """
var atob = function (s) {
  var A = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/', out = '', buf = 0, bits = 0;
  for (var i = 0; i < s.length; i++) { var c = s[i]; if (c === '=') break;
    buf = (buf << 6) | A.indexOf(c); bits += 6;
    if (bits >= 8) { bits -= 8; out += String.fromCharCode((buf >> bits) & 255); } }
  return out; };
var document = { createElement: function () { return { getContext: function () { return null; } }; },
                 getElementById: function () { return null; } };
"""


def _pack(a):
    scale = float(a.max())
    q = np.round(a / scale * 65535).astype("<u2")
    return dict(b64=base64.b64encode(q.tobytes()).decode(), scale=scale), q.astype(float) * scale / 65535


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    surfaces, decoded = [], []
    for k in range(3):
        D, S = rng.random((SRC, SRC)) + 0.2, rng.random((SRC, SRC)) ** 4
        (pD, dD), (pS, dS) = _pack(D), _pack(S)
        surfaces.append(dict(name=f"surface_{k + 1:03d}.npz", D=pD, S=pS))
        decoded.append(dict(D=dD, S=dS))
    sp = dict(V.SPACE, n=NDISP, source_n=SRC, exposure=1.3, n_surfaces=3, planes=V.PLANES)
    ctx = MiniRacer()
    ctx.eval("var window = {}; var module = undefined;" + STUBS)
    ctx.eval(f"window.RENDERS = {json.dumps(dict(n=SRC, surfaces=surfaces))}; window.SPACE = {json.dumps(sp)};")
    ctx.eval(open(os.path.join(KIT, "webapp", "surface.js")).read())
    return ctx, sp, decoded


def _js_image(ctx, sp, p, view, hl):
    return np.array(json.loads(ctx.eval(
        f"JSON.stringify(Array.from(Surface.image({json.dumps(p)}, {json.dumps(view)}, {json.dumps(hl)}, window.SPACE)))"
    ))).reshape(NDISP, NDISP)


def _py_image(sp, r, p, view, hl):
    D = V.resample(r["D"], p["scale"], view["dx"], view["dy"], n=NDISP)
    S = V.resample(r["S"], p["scale"], view["dx"], view["dy"], n=NDISP)
    if hl == "rotated":
        S = S[::-1, ::-1]
    return 2 * np.minimum(1, sp["exposure"] * (p["albedo"] * D + p["ks"] * S)) - 1


@pytest.mark.parametrize("plane", list(V.PLANES))
def test_params_match(setup, plane):
    ctx, sp, _ = setup
    fixed = dict(gloss=0.3, albedo=-0.2, scale=0.4)
    for x, y in [(-1, -1), (0.25, -0.6), (1, 1)]:
        js = json.loads(ctx.eval(f"JSON.stringify(Surface.params({x}, {y}, '{plane}', {json.dumps(fixed)}, window.SPACE))"))
        py = V.params(x, y, plane, fixed)
        for k in py:
            assert js[k] == pytest.approx(py[k], rel=1e-12)


@pytest.mark.parametrize("view,hl,m", [
    (dict(surface=0, dx=0, dy=0), "congruent", 1.0),
    (dict(surface=1, dx=17, dy=40), "congruent", 1.37),
    (dict(surface=2, dx=63, dy=5), "rotated", 2.0),
    (dict(surface=0, dx=31, dy=31), "rotated", 1.0),
])
def test_images_match(setup, view, hl, m):
    ctx, sp, dec = setup
    p = dict(ks=2.1, albedo=0.3, scale=m)
    js = _js_image(ctx, sp, p, view, hl)
    py = _py_image(sp, dec[view["surface"]], p, view, hl)
    assert np.abs(js - py).max() < 1e-9


def test_magnification_one_is_box_average(setup):
    _, _, dec = setup
    D = dec[0]["D"]
    box = D.reshape(NDISP, 2, NDISP, 2).mean((1, 3))
    assert np.abs(V.resample(D, 1.0, n=NDISP) - box).max() < 1e-12


def test_rotation_keeps_specular_pixels_in_aperture(setup):
    _, _, dec = setup
    S = V.resample(dec[0]["S"], 1.5, 5, 9, n=NDISP)
    c = (NDISP - 1) / 2
    i, j = np.mgrid[0:NDISP, 0:NDISP]
    inside = np.hypot(i - c, j - c) <= NDISP / 2 - 2
    assert np.allclose(np.sort(S[inside]), np.sort(S[::-1, ::-1][inside]))


def test_shift_is_periodic_translation(setup):
    _, _, dec = setup
    D = dec[1]["D"]
    a = V.resample(D, 1.0, 0, 0, n=NDISP)
    b = V.resample(D, 1.0, 2, 4, n=NDISP)     # 2 source px = 1 display px at m = 1
    assert np.allclose(np.roll(b, (2, 1), axis=(0, 1)), a)


@pytest.fixture()
def app():
    def make(**cfg):
        base = dict(plane="gloss_albedo", fixed=dict(gloss=0.5, albedo=0.0, scale=0.0), highlights="congruent",
                    surface_mode="fixed", fixed_surface=0, shift="none", aperture="circle",
                    aperture_edge_px=4, catch_rate=0.0, n_directions=8, practice_magnitude=1.2, catch_magnitude=1.2,
                    staircase=dict(target_p=2 / 3, start_magnitude=0.8, down_step=0.08, down_step_final=0.04,
                                   reversals_to_shrink=4, min_magnitude=0.01, max_magnitude=2.0))
        base.update(cfg)
        ctx = MiniRacer()
        rng = np.random.default_rng(1)
        surfaces = [dict(name=f"surface_{k + 1:03d}.npz", D=_pack(rng.random((SRC, SRC)) + 0.2)[0],
                         S=_pack(rng.random((SRC, SRC)))[0]) for k in range(3)]
        sp = dict(V.SPACE, n=NDISP, source_n=SRC, exposure=1.3, n_surfaces=3, planes=V.PLANES)
        ctx.eval(STUBS + "var window = {}; var module = undefined; var performance = {now: () => 0};"
                 "var crypto = {getRandomValues: a => { for (let i = 0; i < a.length; i++) a[i] = Math.floor(Math.random() * 4294967296); return a; }};")
        ctx.eval(f"window.RENDERS = {json.dumps(dict(n=SRC, surfaces=surfaces))}; var RENDERS = window.RENDERS;"
                 f"window.SPACE = {json.dumps(sp)}; window.CONFIG = {json.dumps(base)};")
        ctx.eval(open(os.path.join(KIT, "webapp", "surface.js")).read())
        ctx.eval(open(os.path.join(KIT, "webapp", "app.js")).read())
        return ctx
    return make


def _views(ctx, k=30):
    return [json.loads(ctx.eval("JSON.stringify(App._makeViews())")) for _ in range(k)]


def test_views_experiment_1(app):
    for v in _views(app()):
        assert all(x == dict(surface=0, dx=0, dy=0) for x in v)


def test_views_per_trial(app):
    vs = _views(app(surface_mode="per_trial", shift="per_trial"))
    assert all(v[0] == v[1] == v[2] for v in vs)
    assert len({(v[0]["surface"], v[0]["dx"], v[0]["dy"]) for v in vs}) > 20


def test_views_per_image(app):
    vs = _views(app(surface_mode="fixed", shift="per_image", mirror=True), 60)   # a leftover mirror setting is ignored
    assert all(x["surface"] == 0 for v in vs for x in v)
    assert sum(len({(x["dx"], x["dy"]) for x in v}) == 3 for v in vs) > 55
    assert all(set(x) == {"surface", "dx", "dy"} for v in vs for x in v)


def test_condition_names_the_fixed_variable(app):
    c = app(plane="gloss_scale", highlights="rotated", fixed=dict(gloss=0, albedo=-0.5, scale=0))
    assert json.loads(c.eval("JSON.stringify(App._condition())")) == \
        "gloss_scale | albedo=-0.5 | highlights=rotated | surfaces=fixed | shift=none"


def test_trial_images_use_the_plane(app):
    c = app(plane="scale_albedo", fixed=dict(gloss=1.0, albedo=0, scale=0))
    tr = json.loads(c.eval("const t = App.planTrial(App.makeStaircases()); JSON.stringify({ref: t.ref, probe: t.probe, odd: t.odd, "
                           "stats: t.images.map(i => i.stats)})"))
    assert len(tr["stats"]) == 3
    refs = [s for k, s in enumerate(tr["stats"]) if k + 1 != tr["odd"]]
    assert refs[0]["mean"] == pytest.approx(refs[1]["mean"])     # the two references are identical (experiment 1)


def test_practice_and_catch_get_the_full_step(app):
    """Easy trials must not be cut short at the box edge (they used to be, in about 1 trial in 5)."""
    c = app(catch_rate=1.0)
    out = json.loads(c.eval("""const st = App.makeStaircases(), r = [];
        for (let k = 0; k < 150; k++) for (const pr of [true, false]) {
          const t = App.planTrial(st, pr);
          r.push({practice: t.practice, isCatch: t.isCatch, requested: t.requested, m: t.magnitude, probe: t.probe,
                  dist: Math.hypot(t.probe[0] - t.ref[0], t.probe[1] - t.ref[1])}); }
        JSON.stringify(r)"""))
    assert sum(o["practice"] for o in out) == 150 and sum(o["isCatch"] for o in out) == 150
    for o in out:
        assert o["m"] == pytest.approx(o["requested"]) and o["dist"] == pytest.approx(o["requested"])
        assert max(abs(v) for v in o["probe"]) <= 1 + 1e-9
