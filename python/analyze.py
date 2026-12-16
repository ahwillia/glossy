"""Quick look at pilot data from the web app (no model fitting).

    python python/analyze.py data/alex            # every *.jsonl in the folder (or list files)

Prints overall, catch-trial and per-session accuracy and median response time, and plots proportion correct against
the reference-probe distance (box units), separately for probes that differ mostly along the plane's x variable and
mostly along its y variable. Saves the plot next to the data as pilot_summary.png.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np


def load(paths):
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
    headers, trials = [], []
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "session":
                headers.append(r)
            elif r.get("type") == "trial" and not r.get("practice"):
                r["file"] = os.path.basename(f)
                trials.append(r)
    if not trials:
        raise SystemExit("no trials found")
    conds = {h.get("condition") for h in headers}
    if len(conds) > 1:
        raise SystemExit(f"files mix conditions {sorted(map(str, conds))}: analyse each condition separately")
    return files, headers, trials


def binned(d, c, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() >= 5:
            p = c[m].mean()
            out.append((np.sqrt(lo * hi), p, np.sqrt(p * (1 - p) / m.sum()), int(m.sum())))
    return np.array(out)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    files, headers, T = load(sys.argv[1:])
    ref = np.array([t["ref_xy"] for t in T]); probe = np.array([t["probe_xy"] for t in T])
    correct = np.array([bool(t["correct"]) for t in T]); catch = np.array([bool(t["is_catch"]) for t in T])
    rt = np.array([t["rt_ms"] for t in T], float)
    d = np.hypot(*(probe - ref).T)
    along_x = np.abs(probe[:, 0] - ref[:, 0]) >= np.abs(probe[:, 1] - ref[:, 1])
    print(f"{len(files)} files, {len(T)} trials ({catch.sum()} catch)")
    print(f"accuracy: {correct[~catch].mean():.3f} on test trials, {correct[catch].mean() if catch.any() else float('nan'):.3f} "
          "on catch trials (chance 0.333)")
    print(f"median response time {np.median(rt[~catch]):.0f} ms from image onset")
    for f in sorted({t["file"] for t in T}):
        m = np.array([t["file"] == f for t in T]) & ~catch
        print(f"  {f}: {m.sum()} trials, {correct[m].mean():.3f} correct")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = np.geomspace(0.01, 2.5, 12)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    names = dict(gloss="specular strength", albedo="albedo", scale="bump scale")
    # the plane's two variables: the header's stimulus.axes (files from before the oddity core: space.planes)
    vx, vy = (headers[0].get("stimulus") or {}).get("axes") or (headers[0].get("space", {}).get("planes", {}) or {}).get(
        (headers[0].get("config") or {}).get("plane"), ("x", "y"))
    print("condition:", headers[0].get("condition"))
    for sel, lab, col in [(along_x, "mostly " + names.get(vx, vx), "C0"), (~along_x, "mostly " + names.get(vy, vy), "C1")]:
        b = binned(d[sel & ~catch], correct[sel & ~catch].astype(float), edges)
        if b.size:
            ax.errorbar(b[:, 0], b[:, 1], b[:, 2], fmt="o-", color=col, label=lab, ms=4, capsize=2)
    ax.axhline(1 / 3, color="0.6", ls=":", lw=1)
    ax.axhline(2 / 3, color="0.6", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("reference-probe distance (box units)"); ax.set_ylabel("proportion correct")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "too few trials per distance bin (5 needed)", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(files[0])), "pilot_summary.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
