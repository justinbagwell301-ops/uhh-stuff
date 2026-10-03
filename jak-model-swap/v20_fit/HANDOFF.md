# Jak model: v20 notes (2026-10-03)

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
- Not yet tested in game. The video's lower face is still a little wider and softer than v19's.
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

## Next steps / open questions
1. Remove the crease: soften or lower the neck lock and let the neck front follow the chin; try
   sigma 0.06-0.07 and stronger neighbour smoothing; check with clay renders.
2. Add traces for his left side (three-quarter frames 37 and 97, back three-quarter 25 and 85) and
   more front frames (42) to constrain jaw width; the front lower face probably still needs to be
   wider.
3. (done in v20) Build: glb plus INSTALL.bat and RESTORE.bat (copy v18's), previews, and a side-by-side
   clip of the model following the video's head motion (poses exist for the key frames only).
4. Ask the user: is "chin forward and rounder, chin bottom higher, U jaw" the direction they want?
   They had earlier said "weak chin" and "chin too round", which pull against what the video shows.
5. Optional: pull the Cowork task's v42 workspace for its 116-frame tracking.

## Comparison with the Cowork v19 (median outline gap, half-res px)
v18 5.3, Cowork v19 5.7, v20 2.7. v20 was fitted to these traces, so its score is optimistic;
`qa/p1_tex_4way.jpg` and `qa/p2_clay_4way.jpg` compare all three on frames neither build was fitted
to.
