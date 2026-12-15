"""Pack the high-resolution renders into the web app and write the stimulus space.

    python python/build_web.py

Writes
  webapp/renders.js  window.RENDERS: for each surface (renders/hires/surface_*.npz), the diffuse (D) and specular
                     (S) luminance images of one period, as base64 little-endian uint16 with a scale
                     (value = code / 65535 * scale)
  webapp/space.js    window.SPACE: python/space.py's SPACE plus the exposure, sizes and render settings
"""
from __future__ import annotations

import base64
import json
import os

import numpy as np

import space as V

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..")


def pack(a):
    a = np.asarray(a, np.float64)
    scale = float(a.max()) if a.max() > 0 else 1.0
    q = np.clip(np.round(a / scale * 65535), 0, 65535).astype("<u2")
    return dict(b64=base64.b64encode(q.tobytes()).decode(), scale=scale)


def main():
    renders = V.load_hires()
    settings = json.load(open(os.path.join(KIT, "renders", "hires", "settings.json")))
    E = V.exposure(renders)
    src = renders[0][1]["D"].shape[0]
    sp = dict(V.SPACE, n=V.N, source_n=src, exposure=E, n_surfaces=len(renders), planes=V.PLANES,
              render=dict((k, settings[k]) for k in ("envmap", "roughness", "int_ior", "bump", "height_beta",
                                                      "height_fmin", "height_fmax", "spp", "passes")))
    web = os.path.join(KIT, "webapp")
    with open(os.path.join(web, "space.js"), "w") as f:
        f.write("// Written by python/build_web.py. The stimulus space (python/space.py); do not edit by hand.\n")
        f.write("window.SPACE = " + json.dumps(sp, indent=1) + ";\n")
    with open(os.path.join(web, "renders.js"), "w") as f:
        f.write("// Written by python/build_web.py: high-resolution diffuse (D) and specular (S) luminance renders "
                "(one period of each surface), uint16 + scale.\n")
        f.write("window.RENDERS = " + json.dumps(dict(n=src, surfaces=[dict(name=name, D=pack(r["D"]), S=pack(r["S"]))
                                                                       for name, r in renders])) + ";\n")
    print(f"{len(renders)} surfaces ({src} px), exposure {E:.3f}")
    for plane in V.PLANES:
        fixed = dict(gloss=0.5, albedo=0.0, scale=0.0)
        clip = [float((V.luminance(renders[0][1], V.params(x, y, plane, fixed), E) >= 1).mean())
                for x in (-1, 1) for y in (-1, 1)]
        print(f"  {plane}: clipped fraction at the 4 corners (surface 1): " + ", ".join(f"{100 * c:.2f}%" for c in clip))
    print("wrote", os.path.join(web, "space.js"), "and renders.js",
          f"({os.path.getsize(os.path.join(web, 'renders.js')) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
