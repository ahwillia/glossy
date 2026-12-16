"""The oddity core (https://github.com/ahwillia/oddity) that the web app runs, for the tests and the simulator.

The version is the one pinned in webapp/index.html. Its three files are downloaded once from the same pinned
links into .oddity-core/ (not in the repository).
"""
from __future__ import annotations

import os
import re
import urllib.request

KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FILES = ("config.js", "placement.js", "task.js")


def links():
    """The pinned links of webapp/index.html, by file name."""
    page = open(os.path.join(KIT, "webapp", "index.html")).read()
    found = dict((os.path.basename(u), u) for u in re.findall(r'src="(https://[^"]+/core/[^"]+\.js)"', page))
    if set(found) != set(FILES):
        raise RuntimeError("webapp/index.html does not load the three core files from pinned links")
    return found


def version():
    v = {re.search(r"oddity@([^/]+)/", u).group(1) for u in links().values()}
    if len(v) != 1:
        raise RuntimeError(f"webapp/index.html mixes core versions: {sorted(v)}")
    return v.pop()


def path(name):
    """The local copy of one core file, downloading it if needed."""
    folder = os.path.join(KIT, ".oddity-core", version())
    out = os.path.join(folder, name)
    if not os.path.exists(out):
        os.makedirs(folder, exist_ok=True)
        with urllib.request.urlopen(links()[name], timeout=60) as r:
            data = r.read()
        with open(out, "wb") as f:
            f.write(data)
    return out


def source(name):
    return open(path(name)).read()
