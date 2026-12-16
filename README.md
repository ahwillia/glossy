# gloss-discrimination-fields

Discrimination fields for physically rendered surfaces. Bumpy surfaces are rendered with Mitsuba 3 under an HDR
studio environment, in a three-dimensional space of

- **specular strength** (matte → glossy),
- **diffuse albedo** (dark → light),
- **bump scale** (magnification of the surface at fixed steepness),

with optional **incongruent highlights** (the specular image rotated 180°, so the highlights no longer sit on the
bumps that would produce them). A browser app runs a three-image odd-one-out task in one plane of the space at a
time and saves every answer. Fitting a model of the threshold field, such as the Wishart process psychophysical
model (WPPM, [psyphy](https://github.com/flatironinstitute/psyphy)), is done separately from the saved session files
(see [Data format](#data-format)); this repository has no model-fitting dependencies.

The plan is six fields: the three planes through the centre of the space, each with congruent and incongruent
highlights. Two questions: does gloss help observers judge the size of the bumps (gloss × scale), and does gloss leak
into perceived lightness (gloss × albedo)? `doc.pdf` explains the design and the construction of the stimuli, and
shows the stimuli of all six fields.

## Running a session

**Online:** the repository is served with GitHub Pages, so a pilot observer only needs the link
(`https://ahwillia.github.io/glossy/`, which forwards to the app). The page downloads about 22 MB of images
before Start becomes active. At the end the observer downloads the JSONL file and sends it to you: nothing is
uploaded anywhere. The browser also keeps a copy, and remembers where the observer's trial sequence stopped, so
later sessions should use the same browser and subject ID. Their display is uncalibrated, so treat these as
pilot data.

**Locally:** 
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
python python/simulate.py --trials 2000                      # how the placement behaves with a simulated observer
python -m pytest python/tests
```

## Data format

Each session is one JSONL file (one JSON object per line), downloaded at the end of the session (a CSV of the
trials is also offered).

- **First line, `type: "session"`:** subject, session, start time, browser and screen details, the full `config`
  (as run, including the start-screen choices), the stimulus `space` (version, axes, exposure, render settings),
  `condition` (a string naming the plane, the fixed third variable, the highlights, the surface and shift
  settings), and `interleaved` (the placement settings, Sobol seed and start index).
- **One line per trial, `type: "trial"`:**
  - `ref_xy`, `probe_xy`: reference and odd-one-out in the plane's box coordinates, both in [-1, 1]
    (python/space.py maps them to material parameters).
  - `correct`, `response`, `odd_position`, `rt_ms` (from image onset), `shown_ms`, `response_input`.
  - `practice`, `is_catch`, `placement` (`interleaved`, `catch`, `practice`, `staircase` or `plan`); practice
    trials should be dropped before fitting, while catch trials can stay in or be used to estimate lapses.
  - `ref_material`, `probe_material`: specular strength, albedo and magnification.
  - `views`: the surface and shift of each of the three images.
  - `realized_mean`, `realized_sd`, `realized_skew`, `realized_kurt`, `realized_clipped`: statistics of the
    displayed luminance of each image.
  - `ref_id`, `ref_trial`, `ref_start`, `ref_status_after`: the reference's placement history.
- **Last line, `type: "placement_summary"`:** how many references were used, bracketed and capped.

For a fit, the inputs are `ref_xy`, `probe_xy` and `correct` of the non-practice trials of one condition.
`python/data.py` loads a folder of sessions into arrays and refuses to mix conditions. The app can also read a
`webapp/plan.js` of model-chosen trials (`window.PLAN`), written by external fitting code. When there is one, those
trials are run first.

## How the stimuli are made

Each of 16 surfaces is rendered once (`python/render.py --hires`: one 512-pixel period of a periodic height map,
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
| `python/analyze.py`, `data.py` | quick look at data; loading session files (pools a folder, refuses mixed conditions) |
| `python/simulate.py`, `observers.py` | placement simulation; simulated observers |
| `renders/hires/` | the rendered components (`surface_00N.npz`) and their settings |
| `envmaps/` | the HDR environment map (*Studio Small 09*, [Poly Haven](https://polyhaven.com/a/studio_small_09), CC0) |

## Rebuilding the stimuli

```
python python/render.py --hires --surfaces 16  # about 95 s per surface (Mitsuba 3, Apple-GPU backend on a Mac)
python python/build_web.py
python python/make_space_figures.py            # a few minutes
latexmk -pdf doc.tex
```

Rendering settings are `SETTINGS_HI` in `python/render.py`. The axes and exposure are `SPACE` in `python/space.py`.
Changing either changes the space's `version`, so data collected before and after don't pool.
