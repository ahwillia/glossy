// 3-way oddity task in one plane of the gloss x albedo x bump-scale space of rendered surfaces. See README.md.
"use strict";

const App = (() => {
  const C = window.CONFIG, SP = window.SPACE, N = SP.n;
  const $ = id => document.getElementById(id);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  // Calls cb(timestamp) on the next display frame. A timer fallback runs it if no frame comes within 50 ms
  // (a background tab, or a headless browser), so a trial can never stall; frame timing is then lost.
  function onFrame(cb) {
    let done = false;
    const run = t => { if (!done) { done = true; cb(t); } };
    requestAnimationFrame(run);
    setTimeout(() => run(performance.now()), 50);
  }
  const nextFrame = () => new Promise(onFrame);
  const show = id => { for (const s of document.querySelectorAll(".screen")) s.classList.toggle("on", s.id === id); };

  // ---------- random numbers for trial structure ----------
  function seed32() { const a = new Uint32Array(1); crypto.getRandomValues(a); return a[0]; }
  function rand() { return seed32() / 4294967296; }
  function randint(k) { return Math.floor(rand() * k); }

  // ---------- staircases ----------
  function makeStaircases() {
    const s = C.staircase;
    return Array.from({ length: C.n_directions }, () => ({ logm: Math.log10(s.start_magnitude), last: 0, reversals: 0, n: 0 }));
  }
  // Weighted up/down (Kaernbach 1991): down by d after correct, up by d * p / (1 - p) after incorrect.
  function updateStaircase(st, correct) {
    const s = C.staircase;
    const d = st.reversals >= s.reversals_to_shrink ? s.down_step_final : s.down_step;
    const dir = correct ? -1 : +1;
    if (st.last !== 0 && dir !== st.last) st.reversals++;
    st.last = dir;
    st.logm += correct ? -d : d * s.target_p / (1 - s.target_p);
    st.logm = Math.min(Math.max(st.logm, Math.log10(s.min_magnitude)), Math.log10(s.max_magnitude));
    st.n++;
  }
  // Largest t >= 0 with ref + t * (cos, sin) inside [-1, 1]^2.
  function rayLimit(rx, ry, c, s) {
    let t = Infinity;
    if (c > 1e-12) t = Math.min(t, (1 - rx) / c);
    if (c < -1e-12) t = Math.min(t, (-1 - rx) / c);
    if (s > 1e-12) t = Math.min(t, (1 - ry) / s);
    if (s < -1e-12) t = Math.min(t, (-1 - ry) / s);
    return Math.max(t, 0);
  }

  const CIRCLE = C.aperture !== "square";
  const AP = CIRCLE ? Surface.aperture(N, C.aperture_edge_px) : null;
  const STAT_IDX = AP ? AP.inner : null;   // statistics are logged over the fully visible pixels

  // ---------- adaptive trial plan (optional) ----------
  // plan.js, written by python/plan.py from the data collected so far, sets window.PLAN. If it is present, valid
  // for this stimulus space and (if it names one) for this subject, its trials are used in order; catch and
  // practice trials are still added by the app. When the plan runs out, the staircases take over.
  const PLAN = window.PLAN || null;
  let planOK = false, planIndex = 0;
  function planStatus(subject) {
    if (!PLAN) return { ok: false, text: "No trial plan loaded: trials are placed by staircases." };
    if (PLAN.version !== SP.version)
      return { ok: false, text: `WARNING: plan ${PLAN.id} was made for stimulus space "${PLAN.version}", not "${SP.version}"; it will be ignored.` };
    if (subject && PLAN.subject && PLAN.subject !== subject)
      return { ok: false, text: `WARNING: plan ${PLAN.id} was made for subject "${PLAN.subject}"; it will be ignored for "${subject}".` };
    if (PLAN.condition && PLAN.condition !== condition())
      return { ok: false, text: `WARNING: plan ${PLAN.id} was made from "${PLAN.condition}" sessions, but this experiment is "${condition()}" (config.js); it will be ignored.` };
    return { ok: true, text: `Trial plan ${PLAN.id}${PLAN.subject ? ` for ${PLAN.subject}` : ""}: ${PLAN.trials.length} trials from a fit to ${PLAN.based_on ? PLAN.based_on.n_trials : "?"} trials.` };
  }

  // ---------- trial generation and synthesis ----------
  // Interleaved per-reference staircases (placement.js), created at the start of a session.
  let IL = null;
  const sobolKey = subject => `gloss-sobol:${subject}|${condition()}`;
  function startInterleaved(subject) {
    const seed = `${subject}|${condition()}`;
    let start = 0, retired = [];
    try {
      const st = JSON.parse(localStorage.getItem(sobolKey(subject)) || "{}");
      start = st.next_index || 0; retired = st.retired || [];
    } catch (e) { /* no storage, or an old format: start afresh */ }
    IL = new Placement.Interleaved(C.interleaved || {}, seed, start, retired);
    return { seed, start, n_retired_loaded: retired.length };
  }

  function planTrial(staircases, practice = false) {
    const isCatch = !practice && rand() < C.catch_rate;
    const fromPlan = !practice && !isCatch && planOK && planIndex < PLAN.trials.length;
    const interleaved = !practice && !isCatch && !fromPlan && C.placement === "interleaved" && IL !== null;
    let ref, probe, d = -1, angle, requested, m, info = null, il = null;
    if (interleaved) {
      il = IL.next();
      ref = il.ref; probe = il.probe; angle = il.angle; requested = il.requested; m = il.distance;
    } else if (fromPlan) {
      const pt = PLAN.trials[planIndex];
      info = { plan_index: planIndex, kind: pt.kind, scale: pt.scale ?? null, predicted_threshold: pt.predicted_threshold ?? null };
      planIndex++;
      ref = pt.ref.slice(); probe = pt.probe.slice();
      angle = Math.atan2(probe[1] - ref[1], probe[0] - ref[0]);
      m = Math.hypot(probe[0] - ref[0], probe[1] - ref[1]);
      requested = pt.requested_distance ?? m;
    } else if (practice || isCatch) {
      // Easy trials: always the full step. Draw a reference and direction, step whichever way (the direction or
      // its opposite) has more room, and redraw until the full step fits inside the box.
      requested = practice ? C.practice_magnitude : C.catch_magnitude;
      for (let tries = 0; ; tries++) {
        ref = [2 * rand() - 1, 2 * rand() - 1];
        d = randint(C.n_directions); angle = 2 * Math.PI * d / C.n_directions;
        const fwd = rayLimit(ref[0], ref[1], Math.cos(angle), Math.sin(angle));
        const back = rayLimit(ref[0], ref[1], -Math.cos(angle), -Math.sin(angle));
        if (back > fwd) angle += Math.PI;
        if (Math.max(fwd, back) >= requested || tries >= 1000) break;
      }
      m = Math.min(requested, rayLimit(ref[0], ref[1], Math.cos(angle), Math.sin(angle)));
      probe = [ref[0] + m * Math.cos(angle), ref[1] + m * Math.sin(angle)];
    } else {
      ref = [2 * rand() - 1, 2 * rand() - 1];
      d = randint(C.n_directions); angle = 2 * Math.PI * d / C.n_directions;
      requested = 10 ** staircases[d].logm;
      const c = Math.cos(angle), s = Math.sin(angle);
      m = Math.min(requested, rayLimit(ref[0], ref[1], c, s));
      probe = [ref[0] + m * c, ref[1] + m * s];
    }
    const placement = practice ? "practice" : isCatch ? "catch" : fromPlan ? "plan" : interleaved ? "interleaved" : "staircase";
    const odd = 1 + randint(3);
    const points = [1, 2, 3].map(p => (p === odd ? probe : ref));
    const views = makeViews();
    const t0 = performance.now();
    const mat = points.map(xy => Surface.params(xy[0], xy[1], C.plane, C.fixed, SP));
    const images = points.map((xy, k) => {
      const img = Surface.image(mat[k], views[k], C.highlights, SP);
      return { img, stats: Surface.moments(img, STAT_IDX) };
    });
    return {
      practice, ref, probe, d, angle, isCatch, requested, magnitude: m, truncated: m < requested - 1e-12,
      odd, views, il, images, synth_ms: performance.now() - t0, placement, info,
    };
  }

  // The condition a session belongs to: fits pool only sessions with the same condition (python/data.py).
  function condition() {
    const vy = SP.planes[C.plane], third = ["gloss", "albedo", "scale"].find(v => !vy.includes(v));
    return `${C.plane} | ${third}=${C.fixed[third]} | highlights=${C.highlights} | surfaces=${C.surface_mode} | `
         + `shift=${C.shift}`;
  }

  // One view { surface, dx, dy } per image (config: surface_mode, shift).
  function makeViews() {
    const nS = SP.n_surfaces, src = SP.source_n;
    const surf = { fixed: () => C.fixed_surface % nS, per_trial: null, per_image: null }[C.surface_mode];
    if (surf === undefined) throw new Error(`unknown surface_mode "${C.surface_mode}"`);
    if (!["none", "per_trial", "per_image"].includes(C.shift)) throw new Error(`unknown shift "${C.shift}"`);
    const trialSurface = randint(nS);
    const pick = () => ({ dx: randint(src), dy: randint(src) });
    const trialShift = pick();
    return [0, 1, 2].map(() => {
      const surface = C.surface_mode === "fixed" ? surf() : C.surface_mode === "per_trial" ? trialSurface : randint(nS);
      const sh = C.shift === "none" ? { dx: 0, dy: 0 } : C.shift === "per_trial" ? trialShift : pick();
      return Object.assign({ surface }, sh);
    });
  }

  // Do the three images of a trial show different patches of surface?
  const differentViews = () => C.surface_mode === "per_image" || C.shift === "per_image";
  function instructions() {
    const what = "the material (how glossy or how light it looks) or the size of its bumps";
    return differentViews()
      ? "On each trial you will see three patches of bumpy surface, each a different part of a surface. Two of " +
        `them are the same kind of surface and one is different: ${what}. Ignore where the individual bumps are.`
      : "On each trial you will see three images of the same bumpy surface. Two of them look identical and one " +
        `looks different: ${what}.`;
  }

  const toPixel = lum => Math.round(255 * Math.min(Math.max(lum, 0), 1) ** (1 / C.gamma));

  // Image centres (CSS px) relative to fixation (= screen centre). See the texture app for the geometry.
  function layout() {
    const dpr = window.devicePixelRatio || 1, a = N * C.display_scale / dpr, gap = C.gap_px / dpr;
    if (C.layout === "row") {
      const s = a + gap;
      return { a, centres: [[-s, 0], [0, 0], [s, 0]], w: 2 * s + a, up: a / 2, down: a / 2 };
    }
    const s = CIRCLE ? a + gap : (a + gap) * 2 / Math.sqrt(3), R = s / Math.sqrt(3);
    return { a, centres: [[0, -R], [-s / 2, R / 2], [s / 2, R / 2]], w: s + a, up: R + a / 2, down: R / 2 + a / 2 };
  }

  function makeCanvases() {
    const stim = $("stim"), arena = $("arena"), lay = layout(), side = N * C.display_scale;
    arena.style.width = `${lay.w}px`; arena.style.height = `${lay.up + lay.down}px`;
    arena.style.left = `calc(50% - ${lay.w / 2}px)`; arena.style.top = `calc(50% - ${lay.up}px)`;
    stim.innerHTML = "";
    return lay.centres.map(([cx, cyk], k) => {
      const cv = document.createElement("canvas");
      cv.width = side; cv.height = side;
      cv.style.width = cv.style.height = `${lay.a}px`;
      cv.style.left = `${lay.w / 2 + cx - lay.a / 2}px`; cv.style.top = `${lay.up + cyk - lay.a / 2}px`;
      // Clip the canvas to the disc: the corners of its square would otherwise cover the edge of a neighbouring
      // disc (the bottom of the top image), and take clicks meant for the background.
      if (CIRCLE) cv.style.borderRadius = "50%";
      cv.dataset.position = String(k + 1);
      stim.appendChild(cv);
      return cv;
    });
  }

  const scratch = document.createElement("canvas");
  scratch.width = scratch.height = N;
  function draw(cv, img) {
    const sctx = scratch.getContext("2d"), id = sctx.createImageData(N, N), bg = C.background;
    for (let i = 0; i < N * N; i++) {
      const lum = 0.5 + 0.5 * img[i];
      const v = toPixel(AP ? bg + AP.w[i] * (lum - bg) : lum);   // fade to the background in linear luminance
      id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255;
    }
    sctx.putImageData(id, 0, 0);
    const ctx = cv.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(scratch, 0, 0, cv.width, cv.height);
  }

  // ---------- data ----------
  const records = [];
  let storageKey = null;
  function save() {
    try { localStorage.setItem(storageKey, records.map(r => JSON.stringify(r)).join("\n")); } catch (e) { /* storage unavailable */ }
  }
  function toCSV(rows) {
    const flat = rows.map(r => {
      const o = {};
      for (const [k, v] of Object.entries(r)) {
        if (Array.isArray(v)) v.forEach((e, i) => {
          if (Array.isArray(e)) e.forEach((f, j) => { o[`${k}_${i + 1}_${j + 1}`] = f; });
          else o[`${k}_${i + 1}`] = e;
        });
        else o[k] = v;
      }
      return o;
    });
    const cols = [...new Set(flat.flatMap(Object.keys))];
    const esc = v => (v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
    return [cols.join(","), ...flat.map(o => cols.map(c => esc(o[c])).join(","))].join("\n") + "\n";
  }
  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name; document.body.appendChild(a); a.click(); a.remove();
  }
  function base() { const h = records[0]; return `gloss_${h.subject}_s${h.session}`; }
  function downloadJSONL() { download(`${base()}.jsonl`, records.map(r => JSON.stringify(r)).join("\n") + "\n", "application/x-ndjson"); }
  function downloadCSV() { download(`${base()}.csv`, toCSV(records.filter(r => r.type === "trial")), "text/csv"); }

  // ---------- response ----------
  // Arrow keys point at the images: triangle layout Up = top (1), Left = bottom left (2), Right = bottom right (3);
  // row layout Left = 1, Up or Down = middle (2), Right = 3. The number keys 1-3 also work.
  function keyPosition(code) {
    const arrows = C.layout === "row" ? { ArrowLeft: 1, ArrowUp: 2, ArrowDown: 2, ArrowRight: 3 }
                                      : { ArrowUp: 1, ArrowLeft: 2, ArrowRight: 3 };
    if (code in arrows) return arrows[code];
    const m = /^(?:Digit|Numpad)([123])$/.exec(code);
    return m ? +m[1] : 0;
  }
  function waitResponse(canvases, t0 = performance.now()) {      // rt_ms counts from t0 (the images' onset frame)
    return new Promise(resolve => {
      const done = (pos, input) => {
        window.removeEventListener("keydown", onKey);
        canvases.forEach(cv => cv.removeEventListener("click", onClick));
        resolve({ response: pos, rt_ms: performance.now() - t0, response_input: input });
      };
      const onKey = e => {
        if (e.repeat) return;                       // a key held down from the last trial does not answer this one
        const pos = keyPosition(e.code);
        if (pos) { e.preventDefault(); done(pos, e.code); }
      };
      const onClick = e => done(+e.currentTarget.dataset.position, "click");
      window.addEventListener("keydown", onKey);
      canvases.forEach(cv => cv.addEventListener("click", onClick));
    });
  }
  function pause(title, text, button) {
    $("pause-title").textContent = title; $("pause-text").textContent = text;
    $("resume").style.display = button ? "" : "none";
    show("pause");
    return new Promise(r => { $("resume").onclick = () => r(); });
  }

  const r6 = v => Math.round(v * 1e6) / 1e6;

  // ---------- main loop ----------
  async function run(subject, session) {
    storageKey = `gloss:${subject}:${session}:${Date.now()}`;
    records.push({ type: "session", subject, session, started: new Date().toISOString(), user_agent: navigator.userAgent,
                   device_pixel_ratio: window.devicePixelRatio || 1, screen: [screen.width, screen.height],
                   window: [window.innerWidth, window.innerHeight], config: C, space: SP, condition: condition(),
                   plan: planOK ? { id: PLAN.id, n_trials: PLAN.trials.length, created: PLAN.created, based_on: PLAN.based_on } : null });
    save();
    const ilInfo = C.placement === "interleaved" ? startInterleaved(subject) : null;
    records[0].interleaved = ilInfo ? Object.assign({ settings: IL.o }, ilInfo) : null;
    save();
    const staircases = makeStaircases(), canvases = makeCanvases(), bg = toPixel(C.background);
    document.body.style.background = `rgb(${bg},${bg},${bg})`;
    const nPrac = C.n_practice || 0, nTot = nPrac + C.n_trials;
    let next = planTrial(staircases, nPrac > 0);
    for (let i = 1; i <= nTot; i++) {
      const tr = next, t = tr.practice ? i : i - nPrac;
      if (i === nPrac + 1 && nPrac > 0) await pause("Practice done", "The main experiment starts now. Many trials will be hard: just give your best guess.", true);
      show("trial"); $("stim").style.visibility = "hidden"; $("stim").style.opacity = "1";
      $("progress").textContent = tr.practice ? `practice ${t} / ${nPrac}` : `${t} / ${C.n_trials}`;
      tr.images.forEach((im, k) => draw(canvases[k], im.img));
      await sleep(C.fixation_ms);
      $("stim").style.visibility = "visible";
      const onset = await nextFrame();              // the frame on which the images appear
      // Limited viewing (config.view_ms): hide the images on the first frame at least view_ms after onset (to within
      // half a frame), using opacity so that the blank discs can still be clicked. The answer can come later.
      let offset = null, responded = false;
      if (C.view_ms != null) {
        const tick = now => {
          if (responded) return;
          if (now - onset >= C.view_ms - 8) { $("stim").style.opacity = "0"; offset = now; }
          else onFrame(tick);
        };
        onFrame(tick);
      }
      const { response, rt_ms, response_input } = await waitResponse(canvases, onset);
      responded = true;
      const shown_ms = offset != null ? offset - onset : null;   // null: answered while the images were visible
      const correct = response === tr.odd;
      if (tr.placement === "staircase" && !tr.truncated) updateStaircase(staircases[tr.d], correct);
      const ilAfter = tr.il ? IL.update(tr.il.id, correct, tr.il) : null;
      if (tr.il) try {
        localStorage.setItem(sobolKey(subject), JSON.stringify({ next_index: IL.nextIndex, retired: IL.retired }));
      } catch (e) { /* no storage */ }
      records.push({
        type: "trial", subject, session, trial: t, practice: tr.practice, timestamp: new Date().toISOString(),
        ref_xy: tr.ref, probe_xy: tr.probe, direction: tr.d, direction_angle: tr.angle,
        requested_magnitude: tr.requested, magnitude: tr.magnitude, truncated: tr.truncated, is_catch: tr.isCatch,
        odd_position: tr.odd, condition: condition(), response, correct, rt_ms, response_input, shown_ms,
        placement: tr.placement, plan_id: tr.info ? PLAN.id : null, plan_index: tr.info ? tr.info.plan_index : null,
        plan_kind: tr.info ? tr.info.kind : null, plan_scale: tr.info ? tr.info.scale : null,
        predicted_threshold: tr.info ? tr.info.predicted_threshold : null,
        ref_material: (p => ({ ks: r6(p.ks), albedo: r6(p.albedo), scale: r6(p.scale) }))(Surface.params(tr.ref[0], tr.ref[1], C.plane, C.fixed, SP)),
        probe_material: (p => ({ ks: r6(p.ks), albedo: r6(p.albedo), scale: r6(p.scale) }))(Surface.params(tr.probe[0], tr.probe[1], C.plane, C.fixed, SP)),
        views: tr.views.map(v => ({ surface: RENDERS.surfaces[v.surface].name, dx: v.dx, dy: v.dy })),
        realized_clipped: tr.images.map(im => r6(im.stats.clipped)),
        realized_mean: tr.images.map(im => r6(im.stats.mean)), realized_sd: tr.images.map(im => r6(im.stats.sd)),
        realized_skew: tr.images.map(im => r6(im.stats.skew)), realized_kurt: tr.images.map(im => r6(im.stats.kurt)),
        staircase_logm_after: tr.d >= 0 ? staircases[tr.d].logm : null, synth_ms: tr.synth_ms,
        ref_id: tr.il ? tr.il.id : null, ref_trial: tr.il ? tr.il.n : null, ref_start: tr.il ? tr.il.source : null,
        ref_status_after: ilAfter ? ilAfter.status : null,
      });
      save();
      $("stim").style.visibility = "hidden";
      if (C.feedback || tr.practice) {
        const fix = $("fix"); fix.style.color = correct ? "#1a8f3a" : "#c0392b";
        await sleep(C.feedback_ms); fix.style.color = "";
      }
      const t0 = performance.now();
      if (i < nTot) next = planTrial(staircases, i < nPrac);   // synthesize during the blank
      await sleep(Math.max(0, C.blank_ms - (performance.now() - t0)));
      if (!tr.practice && C.break_every && t % C.break_every === 0 && t < C.n_trials)
        await pause("Break", `${t} of ${C.n_trials} trials done. Rest, then continue.`, true);
    }
    if (IL) { records.push(Object.assign({ type: "placement_summary" }, IL.summary())); save(); }
    await pause("Done", "Thank you! Please download the data.", false);
  }

  // ---------- condition menus on the start screen ----------
  // They change CONFIG before the session starts, so the session header's config snapshot and every trial's
  // condition record what was actually run.
  const VIEW_DESIGNS = {
    "1: one fixed image": { surface_mode: "fixed", shift: "none" },
    "2: new view each trial": { surface_mode: "per_trial", shift: "per_trial" },
    "2b: different patches of one surface": { surface_mode: "fixed", shift: "per_image" },
    "3: different surfaces": { surface_mode: "per_image", shift: "per_image" },
  };
  const PLANE_NAMES = { gloss_albedo: "gloss × albedo", gloss_scale: "gloss × bump scale", scale_albedo: "bump scale × albedo" };
  function fill(sel, options, current) {
    sel.innerHTML = "";
    for (const [value, text] of options) {
      const o = document.createElement("option"); o.value = value; o.textContent = text; sel.appendChild(o);
    }
    sel.value = current;
  }
  function setupChoices() {
    const vars = ["gloss", "albedo", "scale"];
    const planeText = p => {
      const third = vars.find(v => !SP.planes[p].includes(v)), m = Surface.params(0, 0, p, C.fixed, SP);
      const val = { gloss: `specular strength ${m.ks.toFixed(2)}`, albedo: `albedo ${m.albedo.toFixed(2)}`,
                    scale: `magnification ${m.scale.toFixed(2)}` }[third];
      return `${PLANE_NAMES[p] || p}, at ${val}`;
    };
    fill($("opt-plane"), Object.keys(SP.planes).map(p => [p, planeText(p)]), C.plane);
    fill($("opt-highlights"), [["congruent", "congruent (physical)"], ["rotated", "rotated 180° (incongruent)"]], C.highlights);
    let views = Object.keys(VIEW_DESIGNS).find(k => VIEW_DESIGNS[k].surface_mode === C.surface_mode && VIEW_DESIGNS[k].shift === C.shift);
    const opts = Object.keys(VIEW_DESIGNS).map(k => [k, k]);
    if (!views) { views = "config"; opts.unshift(["config", `as in config.js (surfaces ${C.surface_mode}, shift ${C.shift})`]); }
    fill($("opt-views"), opts, views);
    $("opt-trials").value = C.n_trials;
    const apply = () => {
      C.plane = $("opt-plane").value;
      C.highlights = $("opt-highlights").value;
      const v = VIEW_DESIGNS[$("opt-views").value];
      if (v) Object.assign(C, v);
      const n = parseInt($("opt-trials").value, 10);
      if (n > 0) C.n_trials = n;
      refreshStart();
    };
    for (const id of ["opt-plane", "opt-highlights", "opt-views", "opt-trials"]) $(id).onchange = apply;
  }
  function refreshStart() {
    $("meta").textContent = `${N}px images × ${C.display_scale} device px · ${SP.n_surfaces} rendered surfaces · condition: ${condition()} · ${C.n_trials} trials · view ${C.view_ms} ms · gamma ${C.gamma}`;
    const lay = layout();
    if (lay.w > window.innerWidth || 2 * Math.max(lay.up, lay.down) > window.innerHeight)
      $("meta").textContent += ` · WARNING: the stimuli need ${Math.round(lay.w)}×${Math.round(2 * Math.max(lay.up, lay.down))} px but the window is `
        + `${window.innerWidth}×${window.innerHeight}; go full screen or reduce display_scale.`;
    $("plan").textContent = planStatus("").text;
    $("task-text").textContent = instructions();
  }

  function init() {
    setupChoices();
    refreshStart();
    $("keys").textContent = C.layout === "row" ? "the left, up or right arrow key (left, middle, right image)"
                                               : "the up, left or right arrow key (top, bottom left, bottom right image)";
    for (const b of document.querySelectorAll(".dl-jsonl")) b.onclick = downloadJSONL;
    for (const b of document.querySelectorAll(".dl-csv")) b.onclick = downloadCSV;
    $("go").disabled = false; $("go").textContent = "Start";   // the scripts, renders.js included, have loaded
    $("go").onclick = () => {
      const subject = $("subject").value.trim(), session = $("session").value.trim();
      if (!subject) { $("subject").focus(); return; }
      const st = planStatus(subject);
      planOK = st.ok;
      if (PLAN && !st.ok && !confirm(st.text + " Continue with staircases?")) return;
      run(subject, session);
    };
  }

  if (typeof document !== "undefined" && document.getElementById("go")) init();
  // _usePlan and _planStatus are for tests (python/tests); the start button does the same.
  function _usePlan(subject) { planOK = planStatus(subject).ok; planIndex = 0; return planOK; }
  return { planTrial, makeStaircases, _startInterleaved: startInterleaved, updateStaircase, rayLimit, records, toCSV, _usePlan, _planStatus: planStatus, _makeViews: makeViews, _condition: condition, _keyPosition: keyPosition };
})();
