// Written by python/build_web.py. The stimulus space (python/space.py); do not edit by hand.
window.SPACE = {
 "version": "mitsuba-proto-2",
 "ks_max": 6.0,
 "albedo_min": 0.08,
 "albedo_max": 0.6,
 "scale_min": 1.0,
 "scale_max": 2.0,
 "white_point": 0.9,
 "n": 256,
 "source_n": 512,
 "exposure": 1.281560708439681,
 "n_surfaces": 8,
 "planes": {
  "gloss_albedo": [
   "gloss",
   "albedo"
  ],
  "gloss_scale": [
   "gloss",
   "scale"
  ],
  "scale_albedo": [
   "scale",
   "albedo"
  ]
 },
 "render": {
  "envmap": "studio_small_09_1k.hdr",
  "roughness": 0.08,
  "int_ior": 1.49,
  "bump": 32.0,
  "height_beta": 2.5,
  "height_fmin": 0.008,
  "height_fmax": 0.04,
  "spp": 1024,
  "passes": 16
 }
};
