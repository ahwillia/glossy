"""Tests: the web app's images match python/space.py, and the stimulus set (webapp/stimulus.js) works on the oddity core.

    python -m pytest python/tests
Mostly uses small synthetic "renders" (random periodic images). The oddity core is downloaded once, at the
version webapp/index.html pins (python/core.py).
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


# ---------- the stimulus set (webapp/stimulus.js) on the oddity core ----------
import core  # noqa: E402

CORE_STUBS = """
var window = globalThis;
var crypto = { getRandomValues: function (a) { for (var i = 0; i < a.length; i++) a[i] = Math.floor(Math.random() * 4294967296); return a; } };
var performance = { now: function () { return Date.now(); } };
var __store = {};
var localStorage = { getItem: function (k) { return k in __store ? __store[k] : null; },
                     setItem: function (k, v) { __store[k] = String(v); } };
"""
RNG = "{ rand: Math.random, randint: k => Math.floor(Math.random() * k) }"


def _js(ctx, expr):
    return json.loads(ctx.eval(f"JSON.stringify({expr})"))


def _core_context(space_js, renders_js, options=None):
    ctx = MiniRacer()
    ctx.eval(CORE_STUBS + STUBS.split("var document")[0])
    for f in core.FILES:
        ctx.eval(core.source(f))
    ctx.eval(space_js)
    ctx.eval(open(os.path.join(KIT, "webapp", "surface.js")).read())
    ctx.eval(open(os.path.join(KIT, "webapp", "stimulus.js")).read())
    assert _js(ctx, "window.STIMULUS.scripts") == ["renders.js"]
    ctx.eval(renders_js)
    ctx.eval(f"Task.setup(window.STIMULUS, {json.dumps(dict(options=options or {}))});")
    return ctx


@pytest.fixture()
def app():
    """The stimulus set with small synthetic renders: app(views="2b", plane=...) -> (context, space, decoded renders)."""
    def make(**options):
        rng = np.random.default_rng(1)
        surfaces, decoded = [], []
        for k in range(3):
            (pD, dD), (pS, dS) = _pack(rng.random((SRC, SRC)) + 0.2), _pack(rng.random((SRC, SRC)))
            surfaces.append(dict(name=f"surface_{k + 1:03d}.npz", D=pD, S=pS))
            decoded.append(dict(D=dD, S=dS))
        sp = dict(V.SPACE, n=NDISP, source_n=SRC, exposure=1.3, n_surfaces=3, planes=V.PLANES)
        ctx = _core_context(f"window.SPACE = {json.dumps(sp)};",
                            f"window.RENDERS = {json.dumps(dict(n=SRC, surfaces=surfaces))};", options)
        return ctx, sp, decoded
    return make


def _views(ctx, k=30):
    return [_js(ctx, f"window.STIMULUS.trial(Task.options, {RNG}).views") for _ in range(k)]


def test_runs_the_pinned_core():
    assert core.version() == "v0.1.1"
    ctx = MiniRacer()
    ctx.eval(CORE_STUBS + core.source("config.js") + core.source("placement.js") + core.source("task.js"))
    assert "v" + _js(ctx, "Task.VERSION") == core.version()


def test_views_experiment_1(app):
    for v in _views(app(views="1")[0]):
        assert all(x == dict(surface=0, dx=0, dy=0) for x in v)


def test_views_per_trial_is_the_default(app):
    ctx = app()[0]
    assert _js(ctx, "Task.options") == dict(plane="gloss_albedo", highlights="congruent", views="2")
    vs = _views(ctx)
    assert all(v[0] == v[1] == v[2] for v in vs)
    assert len({(v[0]["surface"], v[0]["dx"], v[0]["dy"]) for v in vs}) > 20


def test_views_per_image(app):
    vs = _views(app(views="2b")[0], 60)
    assert all(x["surface"] == 0 for v in vs for x in v)
    assert sum(len({(x["dx"], x["dy"]) for x in v}) == 3 for v in vs) > 55
    assert all(set(x) == {"surface", "dx", "dy"} for v in vs for x in v)
    vs = _views(app(views="3")[0], 60)
    assert len({x["surface"] for v in vs for x in v}) == 3 and any(len({x["surface"] for x in v}) > 1 for v in vs)


def test_condition_names_the_fixed_variable(app):
    assert _js(app(plane="gloss_scale", highlights="rotated", views="1")[0], "Task.condition()") == \
        "gloss_scale | albedo=0 | highlights=rotated | surfaces=fixed | shift=none"
    assert _js(app()[0], "Task.condition()") == \
        "gloss_albedo | scale=0 | highlights=congruent | surfaces=per_trial | shift=per_trial"
    assert _js(app(plane="scale_albedo")[0], "Task.axes()") == ["scale", "albedo"]


def test_every_condition_has_a_fingerprint(app):
    ctx = app()[0]
    conds = _js(ctx, """(() => { const S = window.STIMULUS, out = [];
        for (const p of S.options[0].choices) for (const h of S.options[1].choices) for (const v of S.options[2].choices)
          out.push(S.condition({ plane: p[0], highlights: h[0], views: v[0] }));
        return out; })()""")
    assert len(set(conds)) == 24 and set(conds) == set(_js(ctx, "Object.keys(window.STIMULUS.fingerprints)"))


def test_trial_records_material_view_and_statistics(app):
    ctx = app(plane="scale_albedo", views="1")[0]
    ctx.eval("Task.startPlacement('s');")
    tr = _js(ctx, """(() => { const t = Task.planTrial(false), r = Task.trialRecord(t, 1, 's', '1', { response: 1 }, null);
        return { odd: t.odd, images: r.images, ref: r.stimulus_ref, probe: r.stimulus_probe, context: r.context, xy: [r.ref_xy, r.probe_xy] }; })()""")
    assert len(tr["images"]) == 3 and tr["context"]["views"] == [dict(surface=0, dx=0, dy=0)] * 3
    refs = [im for k, im in enumerate(tr["images"]) if k + 1 != tr["odd"]]
    odd = tr["images"][tr["odd"] - 1]
    assert refs[0] == refs[1]                                    # the two references are identical (design 1)
    assert set(odd) == {"material", "surface", "dx", "dy", "mean", "sd", "skew", "kurt", "clipped"}
    assert odd["surface"] == "surface_001.npz" and refs[0]["material"] == tr["ref"] and odd["material"] == tr["probe"]
    for xy, m in zip(tr["xy"], (tr["ref"], tr["probe"])):       # the logged material is the plane's point
        py = V.params(xy[0], xy[1], "scale_albedo", dict(gloss=0.5, albedo=0.0, scale=0.0))
        assert all(m[k] == pytest.approx(py[k], abs=1e-6) for k in py)


@pytest.mark.parametrize("hl", ["congruent", "rotated"])
def test_displayed_pixels_are_those_of_the_old_app(app, hl):
    """The core shows the same bytes as the app this replaced: L faded into the background in linear light by a
    raised-cosine aperture, then round(255 L^(1/2.2))."""
    ctx, sp, dec = app(views="1", highlights=hl)
    xy, view = [0.3, -0.4], dict(surface=0, dx=0, dy=0)
    got = np.array(_js(ctx, f"Array.from(Task.pixels(window.STIMULUS.image({xy}, 0, {{ views: [{json.dumps(view)}] }}, Task.options)))"))
    got = got.reshape(NDISP, NDISP, 4)
    lum = 0.5 + 0.5 * _py_image(sp, dec[0], V.params(xy[0], xy[1], "gloss_albedo", dict(gloss=0.5, albedo=0.0, scale=0.0)), view, hl)
    i, j = np.mgrid[0:NDISP, 0:NDISP]
    r, R, edge, bg = np.hypot(i - (NDISP / 2 - 0.5), j - (NDISP / 2 - 0.5)), NDISP / 2, 4, 0.2
    w = np.where(r <= R - edge, 1.0, np.where(r < R, 0.5 * (1 + np.cos(np.pi * (r - (R - edge)) / edge)), 0.0))
    want = np.round(255 * np.clip(bg + w * (lum - bg), 0, 1) ** (1 / 2.2))
    assert (got[..., 3] == 255).all() and (got[..., 0] == got[..., 1]).all() and (got[..., 1] == got[..., 2]).all()
    assert np.abs(got[..., 0] - want).max() <= 1 and (got[..., 0] != want).mean() < 0.002    # rounding ties only


def test_real_renders_pass_the_interface_check_with_the_declared_fingerprints():
    web = os.path.join(KIT, "webapp")
    if not os.path.exists(os.path.join(web, "renders.js")):
        pytest.skip("webapp/renders.js has not been built")
    ctx = _core_context(open(os.path.join(web, "space.js")).read(), open(os.path.join(web, "renders.js")).read())
    out = _js(ctx, "Task.check(window.STIMULUS)")
    assert out["problems"] == [] and out["combinations"] == 24
    assert out["fingerprints"] == _js(ctx, "window.STIMULUS.fingerprints")
