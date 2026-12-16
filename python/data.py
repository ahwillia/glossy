"""Reading the web app's session files (JSONL). Sessions are pooled by condition."""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np


def _flag(v):
    return str(v).lower() == "true"


def load_session(path):
    """Returns (header dict or None, list of trial dicts). Practice trials are dropped."""
    header, trials = None, []
    if path.endswith(".csv"):
        with open(path) as f:
            for r in csv.DictReader(f):
                if _flag(r.get("practice", "false")):
                    continue
                trials.append(dict(
                    ref_xy=[float(r["ref_xy_1"]), float(r["ref_xy_2"])],
                    probe_xy=[float(r["probe_xy_1"]), float(r["probe_xy_2"])],
                    correct=_flag(r["correct"]), is_catch=_flag(r["is_catch"]),
                    placement=r.get("placement", ""), session=r.get("session", "")))
        return header, trials
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "session":
                header = r
            elif r.get("type") == "trial" and not r.get("practice", False):
                trials.append(r)
    return header, trials


def condition(header):
    """The condition a session belongs to (plane, fixed value, highlights, surfaces, shift), as the app logs it."""
    return header.get("condition", "?")


def plane(header):
    """The plane of a session: the app's "plane" option (older files: config.plane)."""
    return (header.get("options") or {}).get("plane") or (header.get("config") or {}).get("plane", "gloss_albedo")


def expand(paths):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
    return out


def load(paths):
    """Pool trials from several files or folders. Returns (headers, dict of arrays)."""
    headers, rows = [], []
    for p in expand(paths):
        h, t = load_session(p)
        headers.append(h)
        for r in t:
            r = dict(r)
            r["file"] = os.path.basename(p)
            rows.append(r)
    if not rows:
        raise SystemExit("no trials found in " + ", ".join(paths))
    conds = {condition(h) for h in headers if h is not None}
    if len(conds) > 1:
        raise SystemExit("these files come from different conditions:\n  " + "\n  ".join(sorted(conds))
                         + "\nkeep each condition's sessions in its own folder")
    T = dict(
        ref=np.array([r["ref_xy"] for r in rows], float),
        probe=np.array([r["probe_xy"] for r in rows], float),
        correct=np.array([bool(r["correct"]) for r in rows]),
        is_catch=np.array([bool(r.get("is_catch", False)) for r in rows]),
        placement=np.array([r.get("placement", "") for r in rows]),
        file=np.array([r["file"] for r in rows]),
    )
    return headers, T
