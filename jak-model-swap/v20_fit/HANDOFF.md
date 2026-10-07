# Jak model: v20 notes (2026-10-03)

## How to resume in a fresh container
```
pip install numpy scipy opencv-python-headless pillow bpy
apt-get install -y libegl1 libgl1 libegl-mesa0 libgl1-mesa-dri libglx-mesa0
W=/home/user/work; mkdir -p $W/trk $W/fr $W/fr30
cp -r jak-model-swap/v20_fit/py $W/py
cp jak-model-swap/v20_fit/ref/v18.glb $W/v18.glb
cp jak-model-swap/v20_fit/ref/v20.glb $W/v19.glb      # current release; the scripts call it v19.glb
cp jak-model-swap/v20_fit/ref/jak1_upscaled.mp4 $W/
cp jak-model-swap/v20_fit/data/*.json jak-model-swap/v20_fit/data/*.npy $W/trk/
cp jak-model-swap/v20_fit/data/lm3d.json $W/
cd $W && ffmpeg -i jak1_upscaled.mp4 -vf fps=10 fr/f_%03d.png && ffmpeg -i jak1_upscaled.mp4 -vf fps=30 fr30/f_%04d.png
```
`ref/` holds the reference video (the repo is private), the v18 base glb and the current v20 glb.
Scripts expect `trk/keyposes.json`, `trk/traces3.json` and `trk/track_final.json` (all in `data/`).
The current head is `data/V_v19.npy` (copy it to `trk/V_t12_fair6.npy` for `combo*.py`). Set
`EYE_LO=0.02 EYE_HI=0.07` for every fitting or verification script.
For v25: also `cp ref/v23.glb $W/v23.glb`, `mkdir $W/bake` and copy `data/eye_manual.json`,
`data/ps3eye_shape.npy`, `data/ps3eye_centre.npy` to `$W/bake/`; then `py/build_v25.sh 0.03 v25` and
`python3 py/finish25.py v25 v25.glb v25_preview.glb` (animated) and `py/build_v25.sh 0.03 v25s` +
`python3 py/finish25.py v25s v25s.glb` (static). Previews: `brender.py ... flat` uses the Standard view
transform so colours are the texture's own.

## Goal
Make Jak's head in the OpenGOAL model swap (`eichar-lod0.glb`) look like Jak in the PS3 Collection
launcher video (`jak1_upscaled.mp4`). The user's latest feedback, given to the Cowork task
"Continue 2.txt work" after v18:

> "make the model do the same movements and frame by frame edit the face to confidently sculpt this
> face angle by angle ... it's the cheek bone and down you are struggling with. the eyes look good"

Standing feedback from earlier rounds: goggles sit on the forehead; brows sharp and level, not mad or
sad; Jak has a weak chin and a broad U-shaped jawline; the jawline is flush with the side of the head;
not chubby; no hard angles or creases.

## Where things come from
- **v18 HD** (`../JakDaxter_ModelSwap_OpenGOAL_v18_HD.zip`) was made by the Cowork task
  (session_015fFbsKdswD1yZb66JFLvxH). It is the baseline here: a high-detail sculpted head on the v17
  body and rig, with INSTALL.bat and RESTORE.bat.
- That Cowork task stopped on its usage limit mid-way through a "v42" frame-tracking candidate. Its
  workspace (`~/w/trk`, `~/w/v42`, `~/w/ps3`, scripts) only exists inside that Cowork task. Ask it to zip
  that workspace into Downloads if you want it.
- The reference video `jak1_upscaled.mp4` (2172x1744, 59.94 fps, 13.5 s, loops about every 6 s) is
  **not** in the repo. The user has to attach it again. Frames were extracted with
  `ffmpeg -i jak1_upscaled.mp4 -vf fps=10 fr/f_%03d.png`; frame numbers below use this 10 fps indexing.

## Decisions
1. Continue from v18, not from the Cowork task's unfinished v42.
2. Only the face from the cheekbones down may change. Eyes, eyelids, brows, forehead, goggles, ears,
   hair and back of head stay fixed. The nose is locked, the lips are pinned (the mouth and nose already
   match the video), and the neck below the chin is mostly locked.
3. Every change is left-right symmetric and smooth: about 22 mirrored side control points plus 7
   centre-line control points, each a Gaussian of radius 0.05, solved by regularised Gauss-Newton.
   Earlier per-vertex solves crumpled the mouth area, so they were dropped.
4. Head pose per frame comes from hand-marked landmarks (eyes, red lens, left goggle, nose, earrings),
   then automatic alignment of the eye and goggle outlines and the upper-face outline (nose level and
   up) to the video's edges. Focal length is 6000 px. Chaining the tracking from frame to frame failed
   (it drifted into the background), so key frames are fitted independently.
5. Outline targets are traced by hand on the video, which is more reliable than automatic edge
   finding against the collar, neck and Daxter:
   - Side views (4, 61, 64, 70, 121) and the three-quarter view 13: chin and jaw outline against the
     background or collar. Matched to the model's true outline (a depth jump in the render).
   - Front views (46, 109): cheek-side outlines (true edges) plus the chin-bottom curve. The chin
     bottom is matched to the model's "jawline", where the skin starts facing downward (normal_y <
     -0.35). Frame 100: chin bottom only.

## Findings: v18 against the video (poses fitted, eyes, goggles and nose lined up)
- Mouth and nose positions match well.
- Side views: v18's chin slopes straight back from the lower lip. The video's chin comes forward into
  a rounded bump, and the underside of its jaw runs back nearly level.
- Front views: v18's chin bottom is about 25 px (full res) lower than the video's. v18's jaw sides
  run straight down (a V); the video's curve into a broad U higher up, and its lower face is wider
  and rounder.
- The video's eyes sit a little differently from v18's relative to the goggles (about 14 px
  symmetric residual in front views). The user is happy with the eyes, so they were left alone.

## Status
- **v20 is built**: `../JakDaxter_ModelSwap_OpenGOAL_v20_HD.zip`. The head is `data/V_v19.npy`
  (welded head vertices). This build was first published as "v19"; it was renamed v20 because the
  Cowork task also made a v19 (see `../cowork_v19/`). The Blender OBJ in the package comes from
  `py/make_obj.py`.
- Made with: `EYE_LO=0.02 EYE_HI=0.07 NCS=36 NCM=11 python3 fit8.py 6 0.04 300 300 3000 2000 2.02 2.20 t12`,
  then `evalfit.local_fair(..., thr=8, rings=3, iters=6)` on the result, then `glbwrite.build`.
  The settings are radius 0.04 with 36 mirrored side and 11 centre-line control points; fairness
  (Laplacian of the change) weight 2000; the neck fades in between heights 2.02 and 2.20; the eyes are
  protected out to 0.02-0.07 units.
- Result: median gap to the traced outlines is about 1-2 px (half res) on most frames (61 and 100
  about 4-6, against 6-8 for v18). 21 edges are more than 15 degrees sharper than v18 (the
  abandoned t4 had 252). Bone weights, texture mapping and triangles are unchanged; a posed rig test
  is in `qa/posetest.jpg`.
- Not yet tested in game. The video's lower face is still a little wider and softer than v20's.
- `crease.py` measures sharpening against v18; `evalfit.py` gives per-frame outline gaps.

## Code (`py/`); run from a working dir that has `v18.glb`, `fr/`, `trk/`
- Setup used: `pip install numpy scipy opencv-python-headless pillow bpy` (bpy 5.0.1), then
  `apt-get install libegl1 libgl1 libegl-mesa0 libgl1-mesa-dri libglx-mesa0` so Blender can render
  headless.
- `glb.py`: glb reader (accessors, prims, textures). `glbwrite.py`: rewrites POSITION and NORMAL in
  place; `build(src, dst, P, head, Vnew, w)` applies the welded head change and carries it to nearby
  parts (teeth, earrings, mouth-line brow material, collar).
- `cam.py`: OpenCV pinhole camera (Xc = R X + t, W = 2172, H = 1744). `brender.py`: Blender Workbench
  render through those cameras (`tex` or `clay`). `overlay.py`, `cmpsheet.py`, `qa.py`,
  `profplot.py`: QA sheets.
- `model.py`, `scene.py`: point-sampled z-buffer renderer and labels. `headmesh.py`: welded head
  mesh (HeadLegs = `Material__79`), adjacency, normals.
- `lm3d.py`: 3D landmarks. `posefit.py`: key-frame pose fitting (grid of start angles, then
  landmarks plus edge alignment). `refine*.py`, `track.py`: earlier pose experiments (track.py is the
  failed chained tracking).
- `fit7.py`: the current shape fit. Run as
  `python3 fit7.py 6 0.05 300 300 3000 t4` (iters, sigma, lambda, neighbour smoothing, lip pin, tag).
  It uses `trk/traces3.json` and `trk/keyposes.json`. Earlier `fit*.py` and `fitshape*.py` files are
  superseded versions.
- To make a glb from a fit:
  `build('v18.glb', 'out.glb', P, head, np.load('V_t4.npy'), weights3(head.V, eyes))`.

## Data (`data/`)
`keyposes.json` (head pose per key frame; good: 4, 9, 13, 37, 42, 46, 61, 64, 67, 70, 100, 109, 121;
bad: 55, 58, 97, 118), `lm2d_v2.json` (hand-marked landmarks), `traces3.json` (hand-traced outlines,
full-res pixels), `poses_r2.json`, `lm3d.json`.

## Tracking across the whole video and the side-by-side clip
- `data/track_final.json` holds head poses for 78 of the 10 fps frames: every stretch where the face
  is visible (1-13, 37-71, 98-131), minus 12, 14, 55, 72, 116 and 132, which turn too fast and are
  dropped. Each frame starts from the nearest key poses (`py/track2.py`); frames that failed are
  tracked again frame by frame from good neighbours (`py/track3.py`), then lightly smoothed. QA
  overlays are `qa/qa_track_*.jpg`.
- `../v20_side_by_side.mp4` (30 fps, 9 s): video | v18 | v20 head close-ups, with the model following
  Jak's head. Poses are interpolated between tracked frames; short black gaps mark the untracked
  stretches. Made by `py/makevideo.py render`.

## Verification across all 78 frames (`py/verify.py`, `data/verify_all.json`)
Mean distance (half-res px) from the model's lower-face outline to same-direction video edges,
averaged per view group (lower is better):

| group | v18 | Cowork v19 | v20 |
|---|---|---|---|
| side 1-11 | 6.93 | 6.17 | 6.35 |
| front 37-54 | 3.46 | 3.82 | 3.19 |
| turn/profile 56-71 | 6.74 | 6.70 | 6.70 |
| front 98-115 | 4.01 | 3.85 | 4.12 |
| profile 118-131 | 6.77 | 6.18 | 6.46 |

v20 beats v18 on 56 of 78 frames. Overall v20 and the Cowork v19 tie (5.19 each); the Cowork v19
does better in side views and v20 in the first front stretch. This measure cannot see the mouth (the
lip area is excluded), and any video edge counts as a match, so small differences are noisy.

Tested and rejected (`py/combo.py`, `py/combo2.py`): adding chin-forward, jaw-width and cheek-width
modes to v20 lowers the edge score (best 5.02, against 5.39 for v20, averaged equally over the six
view groups), but the clay renders show a bulging chin with a groove under the lip and a ledge
along the jaw (`qa/clay_v21.jpg`). Even jaw width alone (1.2 cm) gives puffy lumps beside the mouth
corners (`qa/clay_v21c.jpg`). v20 stays the release.

## Next steps / open questions
1. User to test v20 in game (face, jaw and talking animation).
2. If the face still needs to be wider or fuller, add width in a way that stays smooth beside the
   mouth corners (the simple width modes made lumps there).
3. Ask the user: is "chin forward and rounder, chin bottom higher, U jaw" the direction they want?
   They had earlier said "weak chin" and "chin too round", which pull against what the video shows.

## Comparison with the Cowork v19 (median outline gap, half-res px)
v18 5.3, Cowork v19 5.7, v20 2.7. v20 was fitted to these traces, so its score is optimistic;
`qa/p1_tex_4way.jpg` and `qa/p2_clay_4way.jpg` compare all three on frames neither build was fitted
to.

## v21 (neck, collar, hair, ears), built by `py/build_v21.py v19.glb v21.glb data/hair_fit.json data/ear_fit2.json`
- Neck: `py/neck.py` extends the head mesh's open bottom loop down to y 1.98 (elliptical tube, skin UVs
  copied from the loop, weights blended from the loop's bones to neckA/chest). Glb rebuilt with
  `py/glbrebuild.py` because the head gains vertices.
- Collar (`py/collar2.py`, a=2.235 b=-0.45 cap=2.30): the collar's top edge is lowered to
  height = a + b*z (capped), measured from the video with `py/measure_collar.py` (front centre) and
  `py/measure_side.py` (side views, with the arms lowered by `py/posed.py` so the shoulders match).
- Hair (`data/hair_fit.json`, `partfit.hair_tf`): height x1.03, sweep back 0.18/unit, width x0.85,
  shift -0.12, tilt 3.7 deg, depth x1.33; fitted by `py/hairfit.py` to `data/hair_traces.json`.
  Free reshaping (`py/pdeform.py`, `py/fit_hair_nr.py`) tangled the hair and was rejected.
- Ears (`data/ear_fit2.json`): rig ear-bone weights select the ear; length x0.65, thickness x0.55,
  small rotation; fitted by `py/earfit2.py` on front frames 46, 37, 100, 109, 42. The video's ears
  are animated (raised and swept back in the profile shots), so profile frames are not used.
- Per-part outline scores, all 78 frames (`py/partscore.py`): hair 5.83 -> 5.16, ears 6.51 -> 6.19.
- Rig test: `qa/posetest_v21.jpg`. Side-by-side: `../v21_side_by_side.mp4`.

## After v21 (not yet in a build)
- Neck tube a=0.075, b=0.080, z0=0.04 (slimmer than v21's 0.088/0.095/0.05) matches the traced
  neck sides in front view better: neck outline gap 7.4 -> 7.0 px full res (`py/neckfit.py`,
  `py/neckeval.py`). Fold into the next build.
- Remaining side-view mismatch: in the video a short stretch of throat shows between the chin and
  the collar flap (frame 4, about 10 px); in the model the collar's front flap covers it.
- Remaining differences are now mostly surface rather than shape: the video's skin is lighter and
  more peach, its irises are larger and darker blue, and its brows are thicker. These are texture
  changes and look different under the game's own lighting.

## v22 (built by `py/build_v22.py v19.glb v22.glb data/collar_sectors_v20.json data/hair_fit.json data/ear_fit2.json`)
- v21's collar edit (one straight edge line) was wrong: measured per sector around the neck
  (`py/collar3.py`: in every tracked frame, find the video's first blue pixel down a vertical line at
  each sector's collar-top position), v20's front and side heights already matched; only the back
  was too tall. v21 fixed the back but flattened the side flaps.
- v22 starts from v20's collar and applies the measured per-sector corrections (`py/collar4.py`,
  symmetrized, smoothed, clipped to [-0.13, +0.04]). Mean |collar top - video|: v20 0.050,
  v21 0.046, v22 0.023 (front 0.019, sides 0.019, back 0.031).
- Neck a=0.075 b=0.080 z0=0.04. Hair and ears as v21.
- The all-part edge score (`partscore.py`) barely separates v20/v21/v22 (differences of about
  0.1 px) and penalises the new chin-to-neck boundary, so it is not used to choose between them.

## v23 = v22 + brows (`py/brows.py v22.glb v23.glb 0.75 5 0.009 1.5`)
- `py/browmeasure.py`: dark-green brow pixels in 36 front frames vs projected brow mesh. v22: model
  brows 33% too long (outer ends), 15 px too low, drooping outward (slope +0.14 vs video -0.09).
- Fix per brow about its inner end: length x0.75, tilt 5 deg (outer end up), raise 0.009, thickness
  x1.5 about the brow centreline, z re-projected onto the forehead. Result: width ratio 0.995, height
  offset 0.3 px, slope -0.08 / +0.13 vs video -0.09 / +0.08, thickness 13-14 px vs video 13
  (`py/browthick.py`).
- Earrings: side views already match (`py/earringfit.py`, `qa/earring_dets.jpg`); the high
  earring edge score came from the far earring leaking through gaps in the point renderer.

## Checked after v23 (no change needed)
- Skin colour (`py/colorsample.py`): video cheek skin BGR [74,112,166] (HSV hue 12, sat 141) vs the
  texture at the same surface points BGR [96,143,197] (hue 14, sat 131). Hue and saturation match;
  the texture is slightly lighter than the lit video. The browner look in the Workbench previews is
  the preview lighting, so the textures are left alone.
- Frames 101-107 (face scores worse for every version): head pose is fine (goggles and eye outlines
  fit); the video's eyes move and blink and the cheeks shift with expression there, which a static
  model can't follow.

## v24 = v23 with the game's animated eyes (`py/animeyes.py v23.glb v24b.glb 0.012`, then the
## painted-eye materials removed so the material list matches the working v16 animated-eye build)
- Game eye meshes: `tools/rip_eyes.json` (programmer_eye_left/right, weighted to neckB). Node extras
  `copy_eye_draws: 1`; painted eyes (Material__74/75) replaced by `EyeMask` (eyelid plates in skin
  colour, `tools/eyelid.py` build_plate) and `EyeLash` (dark band on the upper rim).
- The game iris rests at x=0.124, y=2.485 (texture centre); the video/v23 iris at x=0.105. With v23's
  openings the irises rest toward the outer corners, so the sockets are shifted 1.2 cm outward
  (`socket_shift`); the visible opening is kept inside the game eye's coverage (pulled in up to
  13 mm at the outer corners) so nothing behind the head shows.
- Lower lids pushed forward (`py/eyepush.py`, up to 2.7 cm, smoothed) because the game eye sat in
  front of v23's lower lids. Checks: game eye is frontmost only inside the openings (front view),
  rig test with brows and head turned (`qa/eyepose.jpg`).
- Previews use a stand-in eye texture on the game eye meshes (`*_preview.glb`), not in the game file.
- Trade-off: the game eye is nearly flat, so from the side the eyes look more set-in than the video's.

## v25: what the user's in-game recordings showed, and the fix
The user recorded v24 in game (three clips, Oct 4) and said it "looks nothing like it should".
Target is still the PS3 video; the clips were used only to see how the model actually looks in game.
- In game the head keeps its bind-pose shape (a camera fitted to goggles/nose/eyes lines the bind-pose
  render up), so the jaw bone is not what made the face look long.
- What did: (1) eye openings small and boxy, (2) bright green brows, (3) jaw, under-jaw and neck lit as
  brightly as the cheeks (in the video they are 43-64% of cheek brightness), (4) blotchy old texture
  (mirrored head+legs texture with painted features that no longer match the refitted face).
- Game eye limits (OpenGOAL `merc_replacement.cpp`): `copy_eye_draws` copies the ORIGINAL eye draws
  (original vertices); a custom draw can't get `eye_id`, so the game's eyeballs stay where they are.
  The eye texture centre (iris at rest) maps to x=0.1239, y=2.4855. The video's eyes are centred at
  x=0.098 (hand traced, `data/eye_manual.json`, frames 52 and 109, back-projected onto the game eye).
- Video eye opening: 0.081 wide x 0.121 tall, centroid y=2.490, top at the brows (`data/ps3eye_shape.npy`,
  polar radius about its centroid, +x side; mirror for -x).

### v25 animated (`py/animeyes25.py v23.glb v25e.glb 0.012 v25e_preview.glb 0.03`)
- socket shift 1.2 cm (as v24), then `socket_raise`: socket rim pushed outward (x,y) wherever the video
  opening + 5 mm needs room (up to 2.8 cm at the top), smooth falloff over 3.5 cm.
- opening = video shape centred at x=0.1176 (iris rests 0.6 cm outward of centre), top lowered by a
  3 cm dark band (sin^1.5 taper) which is painted instead; clipped to the game eye's coverage - 3 mm.
### Head texture (`headsplit.py`, `bl_unwrap.py`, `bake_run.py`, `shadefield.py`, `tex25.py`, `facehd.py`)
- Head component of Material__79 (head+neck+ears) split into a new material `FaceHD` with its own
  2048 atlas (Blender smart UV project, 66 deg); legs stay in Material__79; EyeMask uses the same image.
- Base colour = old texture sampled through the old UVs, saturation x1.12, small dark painted details
  removed (median of a 8 mm neighbourhood), nostril cavities painted in the nose's tone.
- Shading = PS3 video projected through the tracked cameras (visibility by splatted z-buffer, grazing and
  occlusion-edge down-weighting, robust mean), luminance only, averaged with the mirror side within
  1.2 cm, holes filled harmonically, divided by cheek brightness (146), clipped 0.45-1.08, gamma 0.7;
  ears held at 0.95 (they move in the video), forehead strip floor 0.78. Interpolated per triangle.
  (A plain AO/normal model explains only R^2=0.18 of the video's shading, so the measured field is used.)
- Dark lid band (RGB 22,18,26) painted on plate and skin texels between the lowered opening and the
  video outline (+1.5 mm).
### Brows (`finish25.brow_recolor`, `brows25.tweak`)
- texture recoloured to mean RGB (50,68,32) with strokes softened; 1.3x thicker about the centreline,
  inner ends 4 mm lower.
### v25 static (`py/eyes_static.py`)
- copy_eye_draws=0; own eyeball = game eye mesh moved so its texture centre is at x=0.098 and scaled
  x1.25 (`EyeStatic`, 256x512 painted: navy iris r=0.0325 (taller 1.3x), lighter lower crescent, pupil,
  highlight, blue-grey white), iris centred at y=2.499 so its top tucks under the lid band; socket not
  shifted; openings centred at the video's x=0.098.
- Tried: pushing this eyeball 8 mm forward with a 12 mm dome (`eyes_static.py ... 0.008 0.012`): hardly
  visible from the side, not used.
### Checks
- `eyecheck.py v25e.glb`: eye pokes through face outside the rim at 0/96 points; openings inside the
  game eye's coverage by construction.
- glb sanity: all prims have POSITION/NORMAL/TEXCOORD_0/JOINTS_0/WEIGHTS_0, weights sum to 1, joints<83.
- `v25_side_by_side.mp4` (`py/makevideo25.py`): every tracked frame, PS3 | v24 | v25 | v25 static.
### Open
- In profile the video's eyes wrap around the side of the head and look bigger; ours are flatter.
- Not yet seen in game (new 2048 texture + one more material).

## v26: neck lump, jaw and cheeks (user: "huge lump on his neck", "smooth jaw", "cheeks way too narrow")
### Side-view poses were wrong (fixed: `fit26/track26.json`)
- Side frames (1-11, 56-71, 117-131) in `track_final.json` were 15-35 deg off: their landmarks had been
  matched to the FAR eye/earring. Hand-marked the NEAR-side eye centre, nose tip, mouth corner and
  earring on 13 side frames (`fit26/marks.json`); per frame PnP (`fit26/retrack.py`) gives 1-7 px;
  poses between marked frames are interpolated (slerp in camera space) and checked on 8 unmarked
  frames (`qa/retrack_check_unmarked_frames.jpg`). Front frames are unchanged.
  Use `fit26/track26.json` for everything from now on (bake: `TRK=fit26/track26.json`).
### Lower head (`fit26/sculpt.py`, params `fit26/prm_v26.json`, welded head `fit26/V_v26.npy`)
- Traced outlines with the corrected poses (`fit26/traces.json`): centre profile on frames 3, 9, 60, 121,
  118 (+ jaw underside on 118), cheek/jaw sides on 46 and 109.
- chin_recede: chin pulled back up to 2.8 cm (0 at the lower lip, full at y=2.255, front only).
- remap: everything below the jaw line Yj(x,z)=2.255+0.26*max(0,0.265-z)+0.3*x^2 is re-laid along
  each meridian (angle about (0, z=0.06)): jaw edge -> under-jaw rising 1.2 cm inward to the throat
  ellipse (rx 0.085, rz 0.125 front / 0.105 back) -> straight neck to the base ring at y=2.0
  (rx 0.078, rz 0.085/0.088, centre z=0.045) inside the collar.
- taper 0.8 cm (lower cheeks toward the chin) and cheek +0.8 cm (y 2.26-2.43); weighted Laplacian
  smoothing (80 iters) up to 4 cm above the jaw line, lips excluded.
- Front outline after: within about +-1 cm of the video (frames 46, 109); profile follows the traces.
- `fit26/build_base.py`: positions + smooth normals, mouth-bone weight faded out below y 2.13-2.23
  (moved to the other joints) so the neck no longer follows the jaw (`qa/jaw_open_test_v23_v26.jpg`).
- v26base.glb -> `py/build_v26.sh 0.03 v26 v26base.glb` + `finish25.py v26 v26.glb v26_preview.glb`;
  static: `py/build_v26.sh 0.03 v26s v26base.glb` + `finish25.py v26s v26s.glb`.
- `fit26/fit.py` (free-form contour fitter) was tried first: it pulled the jaw into a shelf; not used.
- Checks: eyecheck (no poke-through), glb sanity OK; `qa/jaw_fix_v26.jpg` (user's angle, old and
  corrected camera), `../v26_side_by_side.mp4` (`py/makevideo26.py`).

## v27: new eyes, colour palette all around, mouth (user: "needs new eyes", "colour pallet does not match all the way around", "hair fitted to his head better", "lined up pixel for pixel")
Work dir was /home/user/work (not in the repo); tools copied to `fit26/`, `col27/`, `eyes27/`, `py/`.
### Poses
- `fit26/track27.json` = track26 + rear-view poses for frames 25, 33, 84 (`fit26/rear_poses.json`, landmark
  PnP). 81 frames. The video loops every 60 frames (frame k == k+60), 10 fps.
### Eyes (`eyes27/iris.py`)
- The game composites each eye from the iris texture (whole cell at iris-scale 1, cleared to its pixel
  (0,0)), a pupil sprite and a lid sprite; `copy_eye_draws` keeps the ORIGINAL eye geometry, so only the
  texture can change. Jak's iris is tpage `eichar` / `bam-iris-16x16` (only Jak uses it); pupil/lid are in
  `common` (shared, left alone).
- New iris 128x128 (`iris_texture(rx=0.26, ry=0.34)`, measured from the video: iris ~0.059 x 0.095 model
  units, tall oval): navy core -> blue rim, light-blue lower crescent, faint gloss, dark rim, sclera
  (228,233,243) also in pixel (0,0). Ships as
  `custom_assets/jak1/texture_replacements/eichar/bam-iris-16x16.png` (applied at Decompile).
- `preview_eye_rest.png` is the stand-in for the animated preview build only.
- Lid band (`py/tex25.py`): graded from LID_LO at the opening to lid_rgb at the lid line; colours are the
  video's warm dark brown (LID_LO (50,42,32), lid (26,21,16) RGB), not the earlier bluish purple.
### Colours (`col27/sample.py`, `col27/hairtex.py`, `col27/build27.py`)
- Per-vertex video colour samples with z-buffer visibility over 74 frames -> `col27/samples.npz` (work dir).
- Hair: HSV polynomial on (y, z, |x|) (`hair_coefs.npy`), roots toward olive (V*(1-0.28*g)), strand detail
  from the old texture at 0.45; each hair prim gets a new smart-UV atlas + 1024 texture. Stripes gone.
- `split_head`: head tris (min y > 2.385) of Material__64 -> new material `StrapHead` (x(0.72,0.74,0.66),
  video strap ~ (68,50,31)); of Material__72 -> `Sideburns` (x(0.70,0.64,0.60), blur 1.5).
### Mouth (`fit26/mouthfix.py`, `apply_mouth.py`, `membrane.py`, `visopen.py`, `finish26.sh`)
- New mouth-bone weights (oval opening, inner surface by normal), stretched "membrane" tris (jaw 20 deg,
  > 2.5x) get UVs on a dark patch; tris visible at rest (`vis_<tag>.npz` rest > 3 px) are excluded so the
  rest lip line stays clean. Inside of the mouth painted (38,16,12). Lip line = Gaussian along the seam.
  `cutlips.py` (deleting tris) made white holes: not used.
### Build
- `fit26/membrane.py v26 && v26s; fit26/finish26.sh; col27/build27.py v26.glb v27.glb "JDJak v27 (animated)"`
  (same for v26_preview -> v27_preview, v26s -> v27s); then put `eyes27/preview_eye_rest.png` into
  v27_preview's Material__73.
### Open (next)
- Hair SHAPE: the model's tuft is taller/flared; video hair is compact and hugs the back of the head. Fit
  against outlines from side, rear (25/33/84) and front frames (task 17).
- Pixel-level alignment pass over all tracked frames (task 18); Jak 2/3 launcher videos only as a guide.
- Breathing (user: Jak's idle breathing stretches the whole model): keep the neck deep inside the collar;
  test with exaggerated neck/chest poses.
- Face is still a bit flatter/more orange than the video in front views.
