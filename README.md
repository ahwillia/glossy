# gloss-discrimination-fields

Discrimination fields for physically rendered surfaces. Bumpy surfaces are rendered with Mitsuba 3 under an HDR
studio environment, in a three-dimensional space of

- **specular strength** (matte → glossy),
- **diffuse albedo** (dark → light),
- **bump scale** (magnification of the surface at fixed steepness),

with optional **incongruent highlights** (the specular image rotated 180°, so the highlights no longer sit on the
bumps that would produce them). A browser app runs a three-image odd-one-out task in one plane of the space at a
time, and the Wishart process psychophysical model (WPPM, via [psyphy](https://github.com/flatironinstitute/psyphy))
is fitted to the answers to give a field of threshold ellipses.

The plan is six fields: the three planes through the centre of the space, each with congruent and incongruent
highlights. Two questions: does gloss help observers judge the size of the bumps (gloss × scale), and does gloss leak
into perceived lightness (gloss × albedo)? `doc.pdf` explains the design and the construction of the stimuli, and
shows the stimuli of all six fields.

## Running a session

Open `webapp/index.html` in Chrome. No server or installation is needed. Enter a subject ID and choose the
condition on the start screen:

| menu | options |
|---|---|
| plane | gloss × albedo, gloss × bump scale, bump scale × albedo (the third variable is fixed; see `config.js`) |
| highlights | congruent (physical) or rotated 180° (incongruent) |
| views | 1: one fixed image · **2: a new random surface and patch each trial, shared by the three images (default)** · 2b: different patches of one surface · 3: different surfaces |
| trials | session length |

Answer with the arrow keys (↑ top, ← bottom left, → bottom right) or by clicking. Images are shown for 1 s. At the end,
download the JSONL file. Everything else (display gamma, timing, placement settings, the fixed value of the third
variable) is in `webapp/config.js`, and a copy is saved with every session.

**Trial placement.** 50 reference points are active at once and shown in turn. Each has its own direction and its own
staircase aiming at 2/3 correct. A reference retires after at least 2 correct and 2 wrong answers, and the next point
of a scrambled Sobol sequence over position and direction replaces it. New references start at the distance where
their nearest retired neighbours ended. The browser remembers each subject's sequence position and retired
references per condition, so later sessions continue where the last one stopped. See `webapp/placement.js` and
`doc.pdf`, Section 6. The starting distance `alpha` in `config.js` should be tuned with pilot data.

## Analysing data

Keep each condition's sessions in their own folder (the scripts refuse to pool conditions), for example
`data/alex/gloss_albedo_congruent/`.

```
pip install -r requirements.txt
python python/analyze.py data/alex/gloss_albedo_congruent    # accuracy vs distance along each axis
python python/fit.py data/alex/gloss_albedo_congruent        # WPPM fit: threshold ellipses, held-out check
python python/simulate.py --trials 2000                      # how the placement behaves with a simulated observer
python -m pytest python/tests
```

## How the stimuli are made

Each of 8 surfaces is rendered once (`python/render.py --hires`: one 512-pixel period of a periodic height map,
16,384 samples per pixel, direct lighting only) into a diffuse-only image `D` and a specular-only image `S`. Light
adds linearly, so any material is exactly `L = min(1, E * (albedo * D + ks * S))`. A surface scaled up in all three
dimensions renders as the same image magnified, so bump scale is resampling. Shifting the periodic surface gives
other exact views of it. Nothing is rendered during a session, and every point of the space is available exactly
(no grid). `python/space.py` defines the space and the images; `webapp/surface.js` does the same in the browser,
and the tests check that they agree.

| path | what |
|---|---|
| `doc.pdf`, `doc.tex` | design, construction, stimuli of the six fields, placement, pilot instructions |
| `webapp/` | the experiment (`config.js` settings, `placement.js` trial placement, `surface.js` images) |
| `python/render.py` | Mitsuba rendering; `--hires` (the app's surfaces), `--check` (linearity), `--check-magnification` |
| `python/space.py` | the space and image construction (reference for `surface.js`) |
| `python/build_web.py` | packs the renders into `webapp/renders.js` and writes `webapp/space.js` |
| `python/make_space_figures.py` | figures and numbers for `doc.tex` |
| `python/analyze.py`, `data.py`, `fit.py` | quick look at data; loading; WPPM fit |
| `python/simulate.py`, `observers.py` | placement simulation; simulated observers |
| `renders/hires/` | the rendered components (`surface_00N.npz`) and their settings |
| `envmaps/` | the HDR environment map (*Studio Small 09*, [Poly Haven](https://polyhaven.com/a/studio_small_09), CC0) |

## Rebuilding the stimuli

```
python python/render.py --hires --surfaces 8   # about 95 s per surface (Mitsuba 3, Apple-GPU backend on a Mac)
python python/build_web.py
python python/make_space_figures.py            # a few minutes
latexmk -pdf doc.tex
```

Rendering settings are `SETTINGS_HI` in `python/render.py`. The axes and exposure are `SPACE` in `python/space.py`.
Changing either changes the space's `version`, so data collected before and after don't pool.
