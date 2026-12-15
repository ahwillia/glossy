// Experiment settings. A snapshot is saved in each session's header record.
// Change these only between experiments: data collected with different settings should not be pooled.
window.CONFIG = {
  // ---- stimulus geometry ----
  display_scale: 2,         // integer upsampling: 1 image pixel = display_scale *device* pixels (no smoothing)
  gap_px: 48,               // minimum clear gap between neighbouring images, in device pixels
  // "triangle": images at the corners of an equilateral triangle (1 = top, 2 = bottom left, 3 = bottom right),
  // fixation at the centroid. "row": left to right.
  layout: "triangle",
  // Circular aperture (diameter = image size) fading into the background over aperture_edge_px image pixels;
  // "square" shows the full image.
  aperture: "circle",
  aperture_edge_px: 4,
  viewing_distance_cm: 57,  // documentation only

  // ---- which experiment ----
  // The space has three variables, each with a box coordinate in [-1, 1] (python/space.py):
  //   gloss   specular strength 0 ... 6 (cube-root spaced)      albedo  0.08 ... 0.6 (cube-root spaced)
  //   scale   magnification of the bumps 1 ... 2 (log spaced; at fixed bump steepness)
  // An experiment measures one plane: "gloss_albedo" (x = gloss, y = albedo), "gloss_scale" (x = gloss,
  // y = scale) or "scale_albedo" (x = scale, y = albedo). The third variable is fixed at its value in `fixed`.
  plane: "gloss_albedo",
  fixed: { gloss: 0.5, albedo: 0.0, scale: 0.0 },   // box coordinates; gloss 0.5 = specular strength 2.53
  // "congruent": physical highlights. "rotated": the specular image turned 180 degrees about the centre, so the
  // highlights are those of the same surface but in the wrong places (incongruent gloss).
  highlights: "congruent",

  // Which part of which surface each image shows. 8 high-resolution surfaces are rendered.
  // surface_mode: "fixed" (surface fixed_surface for every image), "per_trial" (a random surface per trial, shared
  //   by its three images), "per_image" (a random surface for each image).
  // shift: "none" (the same patch), "per_trial" (a random patch per trial, shared by its three images) or
  //   "per_image" (a different random patch for each image). The surface is periodic, so every patch is an exact
  //   rendering. mirror: true also mirrors left-right at random (at the same level as shift); the studio light is
  //   not quite symmetric, so a mirrored image is very nearly, not exactly, the same lighting.
  // Design 1: fixed / none. Design 2 (default): per_trial / per_trial. Design 2b: fixed / per_image.
  // Design 3: per_image / per_image. The start screen's "Views" menu sets these two together.
  // Keep each condition's data in its own folder: fits pool every file in a folder, and refuse to mix conditions.
  surface_mode: "per_trial",   // default: a random surface each trial ...
  fixed_surface: 0,
  shift: "per_trial",          // ... and a random patch of it, shared by the trial's three images
  mirror: false,

  // ---- luminance ----
  // Image values v in [-1, 1] are linear luminance L = 0.5 + 0.5 v (fraction of display white).
  // Pixel value = round(255 * L^(1/gamma)). Use 2.2 for an uncalibrated sRGB-like display; 1.0 if the display
  // is linearized by a calibration LUT.
  gamma: 2.2,
  background: 0.2,          // linear luminance of the background (the stimuli range from about 0.05 to 0.45)

  // ---- session ----
  n_trials: 400,
  break_every: 100,

  // ---- timing (ms) ----
  fixation_ms: 500,
  // Viewing time: the images are shown for view_ms, then the discs go blank (fixation stays) and the answer can
  // still be given. null = images stay until the response. Each trial logs the measured display time (shown_ms).
  view_ms: 1000,            // as in Hong et al. (2025), colour discrimination
  blank_ms: 500,
  feedback: true,
  feedback_ms: 400,

  // ---- trial placement (box units of the plane's two variables, both in [-1, 1]) ----
  // "interleaved" (default): K references active at once, shown in turn, each with its own direction and its own
  //   weighted up/down staircase (target 2/3 correct); a reference retires after >= 2 correct and >= 2 wrong answers
  //   (or max_trials) and the next point of a scrambled Sobol sequence over (x, y, direction) replaces it. New
  //   references start at the median distance of their nearest retired neighbours (alpha until enough have
  //   retired). The sequence and the retired references carry over to a subject's next session (stored in this
  //   browser per subject and condition), so later sessions start near threshold. See placement.js.
  // "pooled": the older scheme below, one staircase per direction pooled over random references.
  placement: "interleaved",
  interleaved: {
    K: 50,                  // references active at once (a reference comes back every K trials)
    alpha: 0.3,             // starting distance until 10 references have retired: tune with pilot data
    target_p: 2 / 3,
    down: 0.8,              // distance x 0.8 after a correct answer, x 0.8^-2 = 1.56 after an error
    down_first: 0.6,        // larger steps until the reference's first error
    min_correct: 2, min_wrong: 2,
    max_trials: 12,
    neighbours: 5,
  },

  // ---- pooled staircases and catch / practice trials ----
  // Reference uniform over the box; direction = one of n_directions; probe = ref + magnitude * (cos, sin),
  // truncated along the ray at the box edge.
  n_directions: 8,
  catch_rate: 0.05,         // very easy trials, to check attention; they do not update the staircases
  catch_magnitude: 1.2,
  n_practice: 10,           // easy practice trials with feedback, logged with practice: true
  practice_magnitude: 1.2,

  // Weighted up/down staircases (Kaernbach 1991), one per direction, pooled over references, in log10(magnitude).
  // Target p = 2/3: the up step is twice the down step.
  staircase: {
    target_p: 2 / 3,
    start_magnitude: 0.8,
    down_step: 0.08,
    down_step_final: 0.04,
    reversals_to_shrink: 4,
    min_magnitude: 0.01,
    max_magnitude: 2.0,
  },
};
