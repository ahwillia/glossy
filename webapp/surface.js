// Stimulus images for the Mitsuba prototype: physically rendered surfaces in a three-variable space,
// specular strength (gloss) x diffuse albedo x bump scale (magnification). Mirrors python/space.py exactly
// (python/tests checks that they agree).
//
// Each high-resolution surface (python/render.py --hires; one period = SPACE.source_n pixels) has two pre-rendered
// luminance images: D, the diffuse component at albedo 1, and S, the specular component at specular strength 1.
// The image of a point is made from them:
//   1. a view: surface k shifted by (dx, dy) source pixels (periodic), optionally mirrored left-right;
//   2. magnification m: display pixel (i, j) samples the source at its centre + ((j, i) - c) * step,
//      step = (source_n / n) / m, averaging 2 x 2 bilinear samples over the pixel's footprint;
//   3. highlights "rotated": S turned 180 degrees about the aperture centre (incongruent highlights);
//   4. L = min(1, exposure * (albedo * D + ks * S)), returned as v = 2 L - 1 for the shared app code.
const Surface = (() => {
  const RENDERS = window.RENDERS;
  const cache = new Map();

  function decode(p) {
    const bin = atob(p.b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const q = new Uint16Array(bytes.buffer), out = new Float64Array(q.length), k = p.scale / 65535;
    for (let i = 0; i < q.length; i++) out[i] = q[i] * k;
    return out;
  }
  function source(i) {
    if (!cache.has(i)) { const r = RENDERS.surfaces[i]; cache.set(i, { D: decode(r.D), S: decode(r.S) }); }
    return cache.get(i);
  }

  // ---- the space: box coordinates -> material, see python/space.py ----
  const ksOf = (u, sp) => sp.ks_max * ((u + 1) / 2) ** 3;
  const albedoOf = (u, sp) => { const a0 = Math.cbrt(sp.albedo_min), a1 = Math.cbrt(sp.albedo_max); return (a0 + (u + 1) / 2 * (a1 - a0)) ** 3; };
  const scaleOf = (u, sp) => sp.scale_min * (sp.scale_max / sp.scale_min) ** ((u + 1) / 2);

  // Box point (x, y) of `plane` -> { ks, albedo, scale }; `fixed` gives every variable's box coordinate.
  function params(x, y, plane, fixed, sp) {
    const u = Object.assign({}, fixed), [vx, vy] = sp.planes[plane];
    if (!vx) throw new Error(`unknown plane "${plane}"`);
    u[vx] = x; u[vy] = y;
    return { ks: ksOf(u.gloss, sp), albedo: albedoOf(u.albedo, sp), scale: scaleOf(u.scale, sp) };
  }

  function resample(img, src, m, view, n) {
    const step = (src / n) / m, c = (n - 1) / 2, cx = (src - 1) / 2 + view.dx, cy = (src - 1) / 2 + view.dy;
    const out = new Float64Array(n * n), o = step / 4, sgn = view.mirror ? -1 : 1;
    const bil = (x, y) => {
      const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
      const xa = ((x0 % src) + src) % src, ya = ((y0 % src) + src) % src, xb = (xa + 1) % src, yb = (ya + 1) % src;
      return (1 - fy) * ((1 - fx) * img[ya * src + xa] + fx * img[ya * src + xb])
           + fy * ((1 - fx) * img[yb * src + xa] + fx * img[yb * src + xb]);
    };
    for (let i = 0; i < n; i++) {
      const V = (i - c) * step;
      for (let j = 0; j < n; j++) {
        const U = sgn * (j - c) * step;
        out[i * n + j] = 0.25 * (bil(cx + U - o, cy + V - o) + bil(cx + U + o, cy + V - o)
                               + bil(cx + U - o, cy + V + o) + bil(cx + U + o, cy + V + o));
      }
    }
    return out;
  }

  // Displayed D and S for magnification m, a view { surface, dx, dy, mirror } and highlights mode.
  function components(m, view, highlights, sp) {
    const s = source(view.surface % RENDERS.surfaces.length), n = sp.n, src = RENDERS.n;
    const D = resample(s.D, src, m, view, n);
    let S = resample(s.S, src, m, view, n);
    if (highlights === "rotated") S = S.reverse();          // 180 degrees about the centre
    else if (highlights !== "congruent") throw new Error(`unknown highlights "${highlights}"`);
    return { D, S };
  }

  // The image (v = 2 L - 1) for material p = { ks, albedo, scale }.
  function image(p, view, highlights, sp) {
    const { D, S } = components(p.scale, view, highlights, sp), E = sp.exposure;
    const v = new Float64Array(D.length);
    for (let i = 0; i < D.length; i++) v[i] = 2 * Math.min(1, E * (p.albedo * D[i] + p.ks * S[i])) - 1;
    return v;
  }

  // circular aperture: weight 1 inside radius N/2 - edge, raised-cosine taper to 0 at N/2
  function aperture(N, edge) {
    const w = new Float64Array(N * N), inner = [], rim = [], c = N / 2 - 0.5, R = N / 2;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const r = Math.hypot(i - c, j - c), k = i * N + j;
      if (r <= R - edge) { w[k] = 1; inner.push(k); }
      else if (r < R) { w[k] = 0.5 * (1 + Math.cos(Math.PI * (r - (R - edge)) / edge)); if (w[k] > 0) rim.push(k); }
    }
    return { w, inner: Int32Array.from(inner), rim: Int32Array.from(rim) };
  }

  // Statistics of the displayed luminance L = 0.5 + 0.5 v over the pixel list idx, and the clipped fraction.
  function moments(v, idx) {
    const N = idx ? idx.length : v.length, get = idx ? k => 0.5 + 0.5 * v[idx[k]] : k => 0.5 + 0.5 * v[k];
    let m = 0, clipped = 0;
    for (let k = 0; k < N; k++) { const L = get(k); m += L; if (L >= 1 - 1e-12) clipped++; }
    m /= N;
    let m2 = 0, m3 = 0, m4 = 0;
    for (let k = 0; k < N; k++) { const d = get(k) - m, d2 = d * d; m2 += d2; m3 += d2 * d; m4 += d2 * d2; }
    m2 /= N; m3 /= N; m4 /= N;
    return { mean: m, sd: Math.sqrt(m2), skew: m3 / m2 ** 1.5, kurt: m4 / (m2 * m2) - 3, clipped: clipped / N };
  }

  return { params, components, image, aperture, moments };
})();
if (typeof module !== "undefined") module.exports = Surface;
