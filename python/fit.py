"""Fit the Wishart process psychophysical model (WPPM) to oddity data from the web app.

    python python/fit.py data/alex/                       # every .jsonl in the folder
    python python/fit.py data/alex/*.jsonl --mode quick   # a few minutes: checks that everything runs
    python python/fit.py data/alex/ --out fits/alex_week3

Box coordinates are already in [-1, 1]^2 (the plane's two variables, python/space.py), as psyphy expects.
Adapted from an earlier texture experiment; the only changes are the axis labels and pooling by condition.

Outputs, in --out (default fits/<folder or file name>/):
  params_seed0.npz, params_seed1.npz   fitted weights; plan.py starts from seed 0
  fit.json                             settings, losses, threshold field on a 5 x 5 grid, checks
  learning_curve.png                   loss per optimizer step (it should level off)
  ellipses.png                         threshold ellipses (2/3 correct) from both fits, plus the truth if the
                                       data are simulated
  held_out.png                         predicted vs. observed proportion correct on 10% of trials not fitted

Two fits from different random starting points should agree. If they do not, the data do not pin the field
down yet (or the optimizer needs more steps): collect more trials before reading anything into the ellipses.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from psyphy import WPPM, MAPOptimizer, OddityTask, OddityTaskConfig, Prior, TrialData  # noqa: E402
from psyphy.model import GaussianNoise  # noqa: E402
from psyphy.posterior import MAPPosterior, ThresholdConfig, WPPMPredictivePosterior  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import expand, load, plane as plane_of  # noqa: E402

KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

MODES = {
    "quick": dict(steps=1500, mc_fit=100, mc_eval=500),    # a few minutes on a laptop: a smoke test
    "full": dict(steps=4000, mc_fit=200, mc_eval=2000),    # ~15-30 minutes on a laptop CPU: use for results
}
LEARNING_RATE = 1e-3                                       # Adam, decaying to 0 over the run (cosine)
PRIOR = dict(basis_degree=4, extra_embedding_dims=1, variance_scale=4e-3, decay_rate=0.4)
BANDWIDTH = 5e-3
THRESHOLD_CFG = dict(n_theta=16, n_length=300, bounds=(5e-3, 1.5))


def make_model(mc):
    return WPPM(prior=Prior(input_dim=2, **PRIOR), noise=GaussianNoise(),
                likelihood=OddityTask(config=OddityTaskConfig(num_samples=mc, bandwidth=BANDWIDTH)))


def load_params(path):
    z = np.load(path)
    return {k: jnp.asarray(z[k]) for k in z.files}


def threshold_field(params, mc_eval, grid):
    """Threshold covariances (2/3 correct) at the grid points, via psyphy's ellipse search; indefinite
    ellipses (threshold beyond the searched range) are clipped."""
    post = MAPPosterior(model=make_model(mc_eval), params=params)
    S = np.asarray(WPPMPredictivePosterior(param_posterior=post, X=jnp.asarray(grid), n_samples=1,
                                           threshold_pred=True, threshold_config=ThresholdConfig(**THRESHOLD_CFG),
                                           key=jax.random.PRNGKey(0)).mean, float)
    lo, hi = THRESHOLD_CFG["bounds"]
    S = (S + np.swapaxes(S, -1, -2)) / 2
    w, V = np.linalg.eigh(S)
    w = np.where(w <= lo ** 2, hi ** 2, np.clip(w, lo ** 2, hi ** 2))
    return np.einsum("...ij,...j,...kj->...ik", V, w, V)


def distances_along(S, angles):
    """Threshold distance along each angle for each ellipse: 1 / sqrt(u' S^-1 u). Shape (n_points, n_angles)."""
    U = np.stack([np.cos(angles), np.sin(angles)], -1)
    return 1 / np.sqrt(np.einsum("ai,nij,aj->na", U, np.linalg.inv(S), U))


def fit(T, steps, mc, seeds=(0, 1), init=None, lr=LEARNING_RATE, log=print):
    data = TrialData(stimuli=jnp.asarray(np.stack([T["ref"], T["probe"]], 1)),
                     responses=jnp.asarray(T["correct"].astype(int)[:, None]))
    model = make_model(mc)
    out = []
    for s in seeds:
        opt = MAPOptimizer(steps=steps, optimizer=optax.adam(optax.cosine_decay_schedule(lr, steps)))
        t0 = time.time()
        post = opt.fit(model=model, data=data, seed=s, init_params=init)
        loss = np.array(opt.get_history()[1])
        log(f"  fit from seed {s}{' (warm start)' if init is not None else ''}: {time.time() - t0:.0f} s, "
            f"loss over the last 100 steps {loss[-100:].mean():.4f}")
        out.append((post.params, loss))
    return out


def main():
    ap = argparse.ArgumentParser(description="Fit the WPPM to oddity data from the Mitsuba prototype app.")
    ap.add_argument("inputs", nargs="+", help="session files (.jsonl/.csv) or folders of .jsonl files")
    ap.add_argument("--mode", choices=list(MODES), default="full")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--holdout", type=float, default=0.1, help="fraction of trials held out for checking")
    ap.add_argument("--one-fit", action="store_true", help="fit once (seed 0) instead of twice")
    ap.add_argument("--init", default=None, help="params .npz to start from (warm start)")
    a = ap.parse_args()
    cfg = dict(MODES[a.mode])
    if a.steps:
        cfg["steps"] = a.steps
    name = os.path.basename(os.path.normpath(a.inputs[0])).replace(".jsonl", "")
    out = a.out or os.path.join(KIT, "fits", name)
    os.makedirs(out, exist_ok=True)

    headers, T = load(a.inputs)
    files = expand(a.inputs)
    print(f"{len(T['correct'])} trials from {len(files)} files, {T['correct'].mean():.2f} correct; device {jax.devices()[0]}")
    rng = np.random.default_rng(0)
    test = rng.random(len(T["correct"])) < a.holdout
    Tfit = {k: v[~test] for k, v in T.items()}
    Ttest = {k: v[test] for k, v in T.items()}

    fits = fit(Tfit, cfg["steps"], cfg["mc_fit"], seeds=(0,) if a.one_fit else (0, 1),
               init=load_params(a.init) if a.init else None, lr=a.lr)
    for s, (params, _) in enumerate(fits):
        np.savez(os.path.join(out, f"params_seed{s}.npz"), **{k: np.asarray(v) for k, v in params.items()})

    # threshold field on a 5 x 5 grid
    g = np.linspace(-0.8, 0.8, 5)
    grid = np.stack(np.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    fields = [threshold_field(p, cfg["mc_eval"], grid) for p, _ in fits]
    angles = 2 * np.pi * np.arange(16) / 16
    D = [distances_along(S, angles) for S in fields]
    summary = dict(inputs=files, n_trials=int(len(T["correct"])), n_fit=int((~test).sum()), mode=a.mode, cfg=cfg,
                   lr=a.lr, prior=PRIOR, final_loss=[float(l[-100:].mean()) for _, l in fits],
                   grid=grid.tolist(), threshold_cov=[S.tolist() for S in fields])
    if len(D) == 2:
        rel = np.abs(D[1] - D[0]) / D[0]
        summary["seed_disagreement"] = dict(median=float(np.median(rel)), p90=float(np.percentile(rel, 90)))
        print(f"two fits disagree on threshold distance by: median {np.median(rel):.1%}, 90th percentile {np.percentile(rel, 90):.1%}")

    # truth, for simulated data
    truth = None
    obs = headers[0].get("simulated_observer") if headers and headers[0] else None
    if obs:
        from observers import threshold_distances  # noqa: F401 - simulated data only
        truth = np.array([threshold_distances(r, obs, n_dir=16, n_mc=20000)[1] for r in grid])
        rel = np.abs(D[0] - truth) / truth
        summary["truth"] = dict(observer=obs["name"], distances=truth.tolist(),
                                rel_error=dict(median=float(np.median(rel)), p90=float(np.percentile(rel, 90))))
        print(f"fit vs. simulated truth ({obs['name']}): threshold distance error median {np.median(rel):.1%}, "
              f"90th percentile {np.percentile(rel, 90):.1%}")

    # held-out check
    if test.any():
        post = MAPPosterior(model=make_model(cfg["mc_eval"]), params=fits[0][0])
        p_pred = np.asarray(WPPMPredictivePosterior(post, jnp.asarray(np.stack([Ttest["ref"], Ttest["probe"]], 1)),
                                                    n_samples=1, key=jax.random.PRNGKey(1)).mean)
        obs_c = Ttest["correct"].astype(float)
        nb = 6
        b = np.digitize(p_pred, np.quantile(p_pred, np.linspace(0, 1, nb + 1))[1:-1])
        pb = np.array([p_pred[b == i].mean() for i in range(nb)])
        ob = np.array([obs_c[b == i].mean() for i in range(nb)])
        se = np.sqrt(np.clip(ob * (1 - ob), 1e-3, None) / np.array([(b == i).sum() for i in range(nb)]))
        summary["held_out"] = dict(pred=pb.tolist(), obs=ob.tolist(), se=se.tolist(),
                                   worst_z=float(np.max(np.abs(ob - pb) / se)))
        print(f"held out: worst bin {summary['held_out']['worst_z']:.1f} standard errors from the prediction")
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        ax.plot([1 / 3, 1], [1 / 3, 1], color="0.6", lw=0.8)
        ax.errorbar(pb, ob, yerr=2 * se, fmt="o", ms=4)
        ax.set(xlabel="predicted P(correct)", ylabel="observed proportion correct", aspect="equal",
               title="held-out trials (±2 SE)")
        fig.tight_layout(); fig.savefig(os.path.join(out, "held_out.png"), dpi=150); plt.close(fig)

    json.dump(summary, open(os.path.join(out, "fit.json"), "w"), indent=1)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for s, (_, l) in enumerate(fits):
        ax.plot(l, lw=0.6, label=f"fit from seed {s}")
    ax.set(xlabel="optimizer step", ylabel="loss (neg. log posterior / trial)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(out, "learning_curve.png"), dpi=150); plt.close(fig)

    plot_field(grid, D, angles, truth, os.path.join(out, "ellipses.png"),
               axes=PLANE_AXES.get(plane_of(headers[0]) if headers and headers[0] else "", ("x", "y")))
    print("wrote", out)


PLANE_AXES = dict(gloss_albedo=("x: specular strength (matte → glossy)", "y: albedo (dark → light)"),
                  gloss_scale=("x: specular strength (matte → glossy)", "y: bump scale (small → large)"),
                  scale_albedo=("x: bump scale (small → large)", "y: albedo (dark → light)"))


def plot_field(grid, D, angles, truth, path, title=None, scale=0.5, axes=("x", "y")):
    """Threshold contours at each grid point, drawn at `scale` times their size so that neighbours do not overlap."""
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    D = [scale * np.asarray(d) for d in D]
    truth = None if truth is None else scale * np.asarray(truth)
    title = (title + "\n" if title else "") + f"threshold contours (2/3 correct), drawn at {scale:g} x size"
    U = np.stack([np.cos(angles), np.sin(angles)], -1)
    closed = lambda P: np.vstack([P, P[:1]])
    styles = [dict(color="C0", lw=1.2, label="fit (seed 0)"), dict(color="C1", lw=1, ls="--", label="fit (seed 1)")]
    for k, Dk in enumerate(D):
        for i, r in enumerate(grid):
            P = closed(r + Dk[i][:, None] * U)
            ax.plot(*P.T, **{**styles[k], "label": styles[k]["label"] if i == 0 else None})
    if truth is not None:
        for i, r in enumerate(grid):
            ax.plot(*closed(r + truth[i][:, None] * U).T, color="k", ls=":", lw=1.2,
                    label="simulated truth" if i == 0 else None)
    ax.set_aspect("equal"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
    ax.axhline(0, color="0.9", lw=0.5, zorder=0); ax.axvline(0, color="0.9", lw=0.5, zorder=0)
    ax.set_xlabel(axes[0])
    ax.set_ylabel(axes[1])
    if title:
        ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
