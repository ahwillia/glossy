// The gloss stimuli as a stimulus set for the oddity core (https://github.com/ahwillia/oddity).
//
// The space has three variables, each with a box coordinate in [-1, 1] (python/space.py, surface.js):
//   gloss   specular strength 0 ... 6 (cube-root spaced)      albedo  0.08 ... 0.6 (cube-root spaced)
//   scale   magnification of the bumps 1 ... 2 (log spaced; at fixed bump steepness)
// An experiment measures one plane; the third variable is fixed at its value in FIXED. The images themselves
// are made by surface.js from the renders in renders.js.
window.STIMULUS = (() => {
  const SP = window.SPACE;
  const FIXED = { gloss: 0.5, albedo: 0.0, scale: 0.0 };   // box coordinates; gloss 0.5 = specular strength 2.53
  const FIXED_SURFACE = 0;                                  // the surface of the "fixed" designs
  const EDGE = 4;                                           // aperture edge (image pixels), as in `config` below
  // Which part of which surface each image shows. The surface is periodic, so every shifted patch is an exact
  // rendering. (Rotating or mirroring would change the apparent light direction, so neither is used.)
  //   surfaces: "fixed" (FIXED_SURFACE), "per_trial" (a random surface per trial, shared by its three images)
  //             or "per_image" (a random surface for each image)
  //   shift:    "none" (the same patch), "per_trial" or "per_image"
  const DESIGNS = {
    "1": { surfaces: "fixed", shift: "none", text: "1: one fixed image" },
    "2": { surfaces: "per_trial", shift: "per_trial", text: "2: new view each trial" },
    "2b": { surfaces: "fixed", shift: "per_image", text: "2b: different patches of one surface" },
    "3": { surfaces: "per_image", shift: "per_image", text: "3: different surfaces" },
  };
  const PLANE_NAMES = { gloss_albedo: "gloss × albedo", gloss_scale: "gloss × bump scale", scale_albedo: "bump scale × albedo" };
  const VARS = ["gloss", "albedo", "scale"];
  const third = plane => VARS.find(v => !SP.planes[plane].includes(v));
  const r6 = v => Math.round(v * 1e6) / 1e6;
  const material = (xy, opt) => Surface.params(xy[0], xy[1], opt.plane, FIXED, SP);
  const rounded = p => ({ ks: r6(p.ks), albedo: r6(p.albedo), scale: r6(p.scale) });
  function planeText(plane) {
    const m = Surface.params(0, 0, plane, FIXED, SP);
    const value = { gloss: `specular strength ${m.ks.toFixed(2)}`, albedo: `albedo ${m.albedo.toFixed(2)}`,
                    scale: `magnification ${m.scale.toFixed(2)}` }[third(plane)];
    return `${PLANE_NAMES[plane] || plane}, at ${value}`;
  }
  let inner = null;                                         // the fully visible pixels: statistics are logged over them
  const design = opt => {
    const d = DESIGNS[opt.views];
    if (!d) throw new Error(`unknown views "${opt.views}"`);
    return d;
  };

  return {
    name: "glossy",
    version: SP.version,
    title: "Surface odd-one-out (pilot)",
    size: SP.n,
    scripts: ["renders.js"],                                // 22 MB: loaded by the core while the start screen shows "Loading…"
    axes: opt => SP.planes[opt.plane],
    // Each session starts with the core's two display checks, and both only save their result in the header.
    // card_match: the screen's size, from matching a rectangle to a bank card. gamma_match: the display's gamma,
    // from brightness matching; the images still use the nominal gamma of 2.2.
    config: { gamma: 2.2, background: 0.2, aperture: "circle", aperture_edge_px: EDGE, interleaved: { alpha: 0.3 },
              card_match: "log", gamma_match: "log" },
    options: [
      { id: "plane", label: "Plane", value: "gloss_albedo", choices: Object.keys(SP.planes).map(p => [p, planeText(p)]) },
      { id: "highlights", label: "Highlights", value: "congruent",
        choices: [["congruent", "congruent (physical)"], ["rotated", "rotated 180° (incongruent)"]] },
      { id: "views", label: "Views", value: "2", choices: Object.keys(DESIGNS).map(k => [k, DESIGNS[k].text]) },
    ],
    condition(opt) {
      const d = design(opt), v = third(opt.plane);
      return `${opt.plane} | ${v}=${FIXED[v]} | highlights=${opt.highlights} | surfaces=${d.surfaces} | shift=${d.shift}`;
    },
    instructions(opt) {
      const d = design(opt), what = "the material (how glossy or how light it looks) or the size of its bumps";
      return d.surfaces === "per_image" || d.shift === "per_image"
        ? "On each trial you will see three patches of bumpy surface, each a different part of a surface. Two of "
          + `them are the same kind of surface and one is different: ${what}. Ignore where the individual bumps are.`
        : "On each trial you will see three images of the same bumpy surface. Two of them look identical and one "
          + `looks different: ${what}.`;
    },
    // One view { surface, dx, dy } per image.
    trial(opt, rng) {
      const d = design(opt), nS = SP.n_surfaces, src = SP.source_n;
      const pick = () => ({ dx: rng.randint(src), dy: rng.randint(src) });
      const trialSurface = rng.randint(nS), trialShift = pick();
      return { views: [0, 1, 2].map(() => {
        const surface = d.surfaces === "fixed" ? FIXED_SURFACE % nS : d.surfaces === "per_trial" ? trialSurface : rng.randint(nS);
        const sh = d.shift === "none" ? { dx: 0, dy: 0 } : d.shift === "per_trial" ? trialShift : pick();
        return Object.assign({ surface }, sh);
      }) };
    },
    image(xy, k, context, opt) {
      const p = material(xy, opt), view = context.views[k], v = Surface.image(p, view, opt.highlights, SP);
      if (!inner) inner = Surface.aperture(SP.n, EDGE).inner;
      const st = Surface.moments(v, inner), lum = new Float64Array(v.length);
      for (let i = 0; i < v.length; i++) lum[i] = 0.5 + 0.5 * v[i];
      return { lum, log: { material: rounded(p), surface: window.RENDERS.surfaces[view.surface].name, dx: view.dx, dy: view.dy,
                           mean: r6(st.mean), sd: r6(st.sd), skew: r6(st.skew), kurt: r6(st.kurt), clipped: r6(st.clipped) } };
    },
    describe: (xy, opt) => rounded(material(xy, opt)),
    info: opt => ({ space: SP, plane: opt.plane, fixed: FIXED, fixed_surface: FIXED_SURFACE, design: design(opt) }),
    // What the images of each condition should be (index.html?check=1 lists them). The session will not start
    // if this browser makes different images. Update these when the renders or the image code change.
    fingerprints: {
      "gloss_albedo | scale=0 | highlights=congruent | surfaces=fixed | shift=none": "6d77d1e9fd7fdcbb",
      "gloss_albedo | scale=0 | highlights=congruent | surfaces=per_trial | shift=per_trial": "d77ceaa7c1d5c469",
      "gloss_albedo | scale=0 | highlights=congruent | surfaces=per_image | shift=per_image": "7d8b8057e230feb9",
      "gloss_albedo | scale=0 | highlights=congruent | surfaces=fixed | shift=per_image": "09dcee7bd8f4bbcf",
      "gloss_albedo | scale=0 | highlights=rotated | surfaces=fixed | shift=none": "d4331f9be6d2d659",
      "gloss_albedo | scale=0 | highlights=rotated | surfaces=per_trial | shift=per_trial": "b2a8edd945e9a859",
      "gloss_albedo | scale=0 | highlights=rotated | surfaces=per_image | shift=per_image": "3256044c14b8c33c",
      "gloss_albedo | scale=0 | highlights=rotated | surfaces=fixed | shift=per_image": "6b5573cb7b5cdf09",
      "gloss_scale | albedo=0 | highlights=congruent | surfaces=fixed | shift=none": "02424b3d599ef0c1",
      "gloss_scale | albedo=0 | highlights=congruent | surfaces=per_trial | shift=per_trial": "015bc8024c253a1e",
      "gloss_scale | albedo=0 | highlights=congruent | surfaces=per_image | shift=per_image": "96b777400f845940",
      "gloss_scale | albedo=0 | highlights=congruent | surfaces=fixed | shift=per_image": "aebc3ff2d43d7306",
      "gloss_scale | albedo=0 | highlights=rotated | surfaces=fixed | shift=none": "b9f2c4031d85fa3f",
      "gloss_scale | albedo=0 | highlights=rotated | surfaces=per_trial | shift=per_trial": "e3e72ecb69335517",
      "gloss_scale | albedo=0 | highlights=rotated | surfaces=per_image | shift=per_image": "52e46c316cd407c1",
      "gloss_scale | albedo=0 | highlights=rotated | surfaces=fixed | shift=per_image": "e9ba25e454e024d0",
      "scale_albedo | gloss=0.5 | highlights=congruent | surfaces=fixed | shift=none": "7ada1d91d35543a1",
      "scale_albedo | gloss=0.5 | highlights=congruent | surfaces=per_trial | shift=per_trial": "89a62fb3b8cf0e59",
      "scale_albedo | gloss=0.5 | highlights=congruent | surfaces=per_image | shift=per_image": "fe09883f88b600e9",
      "scale_albedo | gloss=0.5 | highlights=congruent | surfaces=fixed | shift=per_image": "905cd8271650dae7",
      "scale_albedo | gloss=0.5 | highlights=rotated | surfaces=fixed | shift=none": "26cccbebf3815c03",
      "scale_albedo | gloss=0.5 | highlights=rotated | surfaces=per_trial | shift=per_trial": "0df64ee8cd7c97a2",
      "scale_albedo | gloss=0.5 | highlights=rotated | surfaces=per_image | shift=per_image": "b248216cc7f1ff96",
      "scale_albedo | gloss=0.5 | highlights=rotated | surfaces=fixed | shift=per_image": "71caf3ec750e2d50",
    },
  };
})();
