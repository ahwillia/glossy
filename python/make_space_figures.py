"""Figures and numbers for the three-variable space (doc.tex): figures/space/*.png, generated/space_numbers.tex.

    python python/make_space_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import space as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..")
FIG = os.path.join(KIT, "figures", "space")
GEN = os.path.join(KIT, "generated")
GAMMA, BG = 2.2, 0.2
FIXED = dict(gloss=0.5, albedo=0.0, scale=0.0)          # config.js default
plt.rcParams.update({"font.size": 7, "font.family": "serif", "savefig.dpi": 300, "image.interpolation": "none"})
R = V.load_hires()
E = V.exposure(R)
NUM = {}


def disc(L, edge=4):
    n = L.shape[0]
    c = n / 2 - 0.5
    i, j = np.mgrid[0:n, 0:n]
    r = np.hypot(i - c, j - c)
    w = np.where(r <= n / 2 - edge, 1.0,
                 np.where(r < n / 2, 0.5 * (1 + np.cos(np.pi * (r - (n / 2 - edge)) / edge)), 0.0))
    return np.clip(BG + w * (L - BG), 0, 1) ** (1 / GAMMA), r <= n / 2 - edge


INNER = disc(np.zeros((V.N, V.N)))[1]


def stats(L):
    v = L[INNER]
    m, sd = v.mean(), v.std()
    return m, sd, ((v - m) ** 3).mean() / sd ** 3, (v >= 1).mean()


def show(ax, L, title=None, fs=5.5):
    ax.imshow(disc(L)[0], cmap="gray", vmin=0, vmax=1, interpolation="none")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fs, pad=2)


def fmt_value(var, u):
    return f"{float(dict(gloss=V.ks_of, albedo=V.albedo_of, scale=V.scale_of)[var](u)):.2f}"


def plane_grid(plane, highlights, path, k=5, cell_stats=True):
    vx, vy = V.PLANES[plane]
    g = np.linspace(-1, 1, k)
    fig, axes = plt.subplots(k, k, figsize=(4.6, 5.0))
    plt.subplots_adjust(left=0.13, right=0.995, top=0.965, bottom=0.085, wspace=0.03, hspace=0.22)
    for i, y in enumerate(g[::-1]):
        for j, x in enumerate(g):
            L = V.luminance(R[0][1], V.params(x, y, plane, FIXED), E, highlights=highlights)
            m, _, sk, cl = stats(L)
            show(axes[i, j], L, f"{m:.2f} / {sk:+.1f}" + (f" / {100 * cl:.1f}%" if cl >= 5e-4 else ""), fs=5)
            if j == 0:
                axes[i, j].set_ylabel(fmt_value(vy, y), fontsize=6.5)
            if i == k - 1:
                axes[i, j].set_xlabel(fmt_value(vx, x), fontsize=6.5)
    fig.text(0.56, 0.012, V.LABELS[vx], ha="center", fontsize=8)
    fig.text(0.015, 0.52, V.LABELS[vy], va="center", rotation=90, fontsize=8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def fig_planes():
    for plane in V.PLANES:
        for hl in ("congruent", "rotated"):
            plane_grid(plane, hl, os.path.join(FIG, f"plane_{plane}_{hl}.png"))


def fig_envmap():
    import mitsuba as mi
    import render as RD
    mi.set_variant("scalar_rgb")
    env = np.array(mi.Bitmap(os.path.join(KIT, "envmaps", RD.SETTINGS_HI["envmap"])), dtype=float)[..., :3]
    Y = env @ np.array([0.2126, 0.7152, 0.0722])
    fig, ax = plt.subplots(figsize=(4.0, 2.1))
    ax.imshow(np.clip(env / np.percentile(Y, 99), 0, 1) ** (1 / GAMMA))
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(os.path.join(KIT, "figures", "envmap.png"), bbox_inches="tight")
    plt.close(fig)


def placement_numbers():
    """The interleaved placement against a simulated observer (python/simulate.py), for the doc."""
    import simulate
    out = {}
    for key, alpha in (("A", 0.3), ("B", 0.1)):
        trials, summ = simulate.run(2000, opts=dict(alpha=alpha), seed="doc", rng=np.random.default_rng(0))
        p = np.array([t["p_true"] for t in trials])
        first = p[: len(p) // 3]
        refs = {}
        for t in trials:
            refs.setdefault(t["id"], []).append(t)
        n = [len(v) for v in refs.values() if v[-1]["status_after"] in ("bracketed", "capped")]
        out.update({f"sim{key}Correct": f"{np.mean([t['correct'] for t in trials]):.2f}",
                    f"sim{key}Info": f"{100 * ((p >= 0.45) & (p <= 0.85)).mean():.0f}",
                    f"sim{key}Easy": f"{100 * (p > 0.85).mean():.0f}",
                    f"sim{key}FirstEasy": f"{100 * (first > 0.85).mean():.0f}",
                    f"sim{key}LaterInfo": f"{100 * ((p[len(p) // 3:] >= 0.45) & (p[len(p) // 3:] <= 0.85)).mean():.0f}",
                    f"sim{key}PerRef": f"{np.mean(n):.1f}", f"sim{key}Refs": str(summ["n_refs"]),
                    f"sim{key}Capped": str(summ["capped"])})
    import observers
    g = np.linspace(-1, 1, 9)
    r = [np.mean(observers.threshold_distances((x, y), observers.VARYING)[1]) for x in g for y in g]
    out["simRange"] = f"{max(r) / min(r):.0f}"
    return out


def fig_scale():
    ms = [1.0, 1.19, 1.41, 1.68, 2.0]
    fig, ax = plt.subplots(1, 5, figsize=(6.3, 1.55))
    plt.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.04)
    for a, m in zip(ax, ms):
        show(a, V.luminance(R[0][1], dict(ks=2.53, albedo=0.26, scale=m), E), f"magnification $m$ = {m:.2f}", fs=7)
    fig.savefig(os.path.join(FIG, "scale.png"))
    plt.close(fig)


def fig_congruence():
    p = dict(ks=6.0, albedo=0.15, scale=1.41)
    Dc, Sc = V.components(R[0][1], p["scale"])
    _, Sr = V.components(R[0][1], p["scale"], highlights="rotated")
    show_S = lambda S: np.minimum(1, S / np.percentile(S, 99.5))
    fig, ax = plt.subplots(1, 5, figsize=(6.3, 1.6))
    plt.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.01, wspace=0.04)
    show(ax[0], np.minimum(1, E * 0.6 * Dc), "diffuse $D$", fs=7)
    show(ax[1], show_S(Sc), "specular $S$ (rescaled)", fs=7)
    show(ax[2], show_S(Sr), "$S$ rotated 180°", fs=7)
    show(ax[3], np.minimum(1, E * (p["albedo"] * Dc + p["ks"] * Sc)), "congruent", fs=7)
    show(ax[4], np.minimum(1, E * (p["albedo"] * Dc + p["ks"] * Sr)), "rotated (incongruent)", fs=7)
    fig.savefig(os.path.join(FIG, "congruence.png"))
    plt.close(fig)
    # close-up
    c = slice(64, 192)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.25))
    plt.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01, wspace=0.03)
    for a, S, t in [(ax[0], Sc, "congruent"), (ax[1], Sr, "rotated (incongruent)")]:
        L = np.minimum(1, E * (p["albedo"] * Dc + p["ks"] * S))
        a.imshow(L[c, c] ** (1 / GAMMA), cmap="gray", vmin=0, vmax=1, interpolation="none")
        a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=8)
    fig.savefig(os.path.join(FIG, "congruence_crops.png"))
    plt.close(fig)


def fig_views():
    p = dict(ks=2.53, albedo=0.26, scale=1.41)
    views = [("surface 1", 0, dict()), ("shifted", 0, dict(dx=170, dy=60)), ("shifted", 0, dict(dx=333, dy=401)),
             ("mirrored", 0, dict(mirror=True)), ("surface 2", 1, dict()), ("surface 3", 2, dict())]
    fig, ax = plt.subplots(1, 6, figsize=(6.3, 1.32))
    plt.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.01, wspace=0.04)
    for a, (t, k, v) in zip(ax, views):
        show(a, V.luminance(R[k][1], p, E, view=v), t, fs=7)
    fig.savefig(os.path.join(FIG, "views.png"))
    plt.close(fig)


def stats_maps(plane, hl, k=11, surfaces=4):
    g = np.linspace(-1, 1, k)
    out = np.zeros((k, k, 4))
    for i, y in enumerate(g):
        for j, x in enumerate(g):
            out[i, j] = np.mean([stats(V.luminance(r, V.params(x, y, plane, FIXED), E, highlights=hl))
                                 for _, r in R[:surfaces]], 0)
    return g, out


def fig_stats():
    fig, ax = plt.subplots(3, 4, figsize=(6.3, 4.9))
    plt.subplots_adjust(left=0.07, right=0.94, top=0.95, bottom=0.07, wspace=0.62, hspace=0.55)
    for r, plane in enumerate(V.PLANES):
        vx, vy = V.PLANES[plane]
        g, C = stats_maps(plane, "congruent")
        _, I = stats_maps(plane, "rotated")
        NUM[f"skewC{plane}"] = C[5, 5, 2]
        NUM[f"skewI{plane}"] = I[5, 5, 2]
        NUM[f"meanDiff{plane}"] = np.abs(C[..., 0] - I[..., 0]).max() / C[..., 0].max()
        NUM[f"clipMax{plane}"] = max(C[..., 3].max(), I[..., 3].max())
        panels = [(C[..., 0], "mean (congruent)", "viridis", None), (C[..., 2], "skewness (congruent)", "magma", None),
                  (I[..., 2], "skewness (rotated)", "magma", None),
                  (I[..., 2] - C[..., 2], "skew: rotated − congruent", "RdBu_r", "sym")]
        lims = (min(C[..., 2].min(), I[..., 2].min()), max(C[..., 2].max(), I[..., 2].max()))
        for c, (Z, t, cm, kind) in enumerate(panels):
            a = ax[r, c]
            if kind == "sym":
                v = np.abs(Z).max()
                im = a.imshow(Z, origin="lower", extent=(-1, 1, -1, 1), cmap=cm, vmin=-v, vmax=v)
            elif "skew" in t:
                im = a.imshow(Z, origin="lower", extent=(-1, 1, -1, 1), cmap=cm, vmin=lims[0], vmax=lims[1])
            else:
                im = a.imshow(Z, origin="lower", extent=(-1, 1, -1, 1), cmap=cm)
            plt.colorbar(im, ax=a, fraction=0.046, pad=0.04).ax.tick_params(labelsize=5)
            a.set_title(t, fontsize=7)
            a.set_xticks([-1, 0, 1]); a.set_yticks([-1, 0, 1]); a.tick_params(labelsize=5)
            a.set_xlabel(vx, fontsize=6, labelpad=1)
            if c == 0:
                a.set_ylabel(vy, fontsize=6, labelpad=1)
    fig.savefig(os.path.join(FIG, "stats.png"))
    plt.close(fig)


def noise(passes=2):
    """RMS render noise of the diffuse component of surface 1 at magnifications 1 and 2, relative to its mean, for the
    hires sample count: two independent renders with `passes` passes each, scaled by sqrt(passes / hires passes).
    Cached in renders/hires/noise.json."""
    path = os.path.join(KIT, "renders", "hires", "noise.json")
    if not os.path.exists(path):
        import render as RD
        RD.set_variant()
        s = dict(RD.SETTINGS_HI, passes=passes)
        h = RD.height(1, s)
        A = RD.render(h, 1.0, 0.0, 41, s)[1]
        B = RD.render(h, 1.0, 0.0, 42, s)[1]
        k = np.sqrt(passes / RD.SETTINGS_HI["passes"])
        out = {}
        for m in (1.0, 2.0):
            a, b = V.resample(A, m), V.resample(B, m)
            out[str(m)] = float(np.sqrt(((a - b) ** 2).mean() / 2) / a.mean() * k)
        json.dump(out, open(path, "w"), indent=1)
    return {float(k): v for k, v in json.load(open(path)).items()}


def numbers():
    mag = json.load(open(os.path.join(KIT, "renders", "magnification.json")))
    st = json.load(open(os.path.join(KIT, "renders", "hires", "settings.json")))
    nm = dict(magCorrD=f"{mag['D']['corr']:.4f}", magCorrS=f"{mag['S']['corr']:.4f}",
              magMeanD=f"{100 * abs(mag['D']['mean_diff']):.2f}", magMeanS=f"{100 * abs(mag['S']['mean_diff']):.2f}",
              hiExposure=f"{E:.3f}", hiSurfaces=str(len(R)), hiSpp=f"{st['spp'] * st['passes']:,}".replace(",", "{,}"))
    for plane in V.PLANES:
        key = plane.replace("_", "")
        nm[f"skewC{key}"] = f"{NUM[f'skewC{plane}']:+.2f}"
        nm[f"skewI{key}"] = f"{NUM[f'skewI{plane}']:+.2f}"
        nm[f"meanDiff{key}"] = f"{100 * NUM[f'meanDiff{plane}']:.1f}"
        nm[f"clipMax{key}"] = f"{100 * NUM[f'clipMax{plane}']:.1f}"
    nm["meanDiffMax"] = f"{100 * max(NUM[f'meanDiff{p}'] for p in V.PLANES):.1f}"
    nm["clipMaxAll"] = f"{100 * max(NUM[f'clipMax{p}'] for p in V.PLANES):.1f}"
    lin = json.load(open(os.path.join(KIT, "renders", "linearity.json")))
    nm["linBias"] = f"{100 * max(abs(r['mean_bias']) for r in lin['results']):.3f}"
    nm.update(placement_numbers())
    nz = noise()
    nm["noiseHi"], nm["noiseLo"] = f"{100 * nz[2.0]:.1f}", f"{100 * nz[1.0]:.1f}"
    os.makedirs(GEN, exist_ok=True)
    with open(os.path.join(GEN, "space_numbers.tex"), "w") as f:
        for k, v in nm.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(json.dumps(nm, indent=1))


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_envmap()
    fig_scale()
    fig_congruence()
    fig_views()
    fig_planes()
    fig_stats()
    numbers()
    print("figures written to", FIG)
