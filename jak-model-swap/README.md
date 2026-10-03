# Jak & Daxter model swap (OpenGOAL, Jak 1)

`JakDaxter_ModelSwap_OpenGOAL_v23.zip` is the latest installable mod: v16 (v15's models with 4x textures and subdivided skin, fur and clothes) with Jak's face reshaped into an egg with a rounded U chin following the user's drawings (cheek line, side jaw curve, egg outline), a softened jaw/chin so the three-quarter and side views have no hard jawline, and his eyes given the game eye's flat-bottom shape. Older versions are kept for comparison: v11 hides Daxter's face; v17 to v20's face edits are dead ends; v22 (jaw lift) was rated too strong in the jaw and chin; v21 is v23 without the jaw softening.

`tools/` rebuilds Jak from the v9 model:

```
pip install pygltflib numpy scipy pillow
cd tools
python3 build_v10.py v9_jak.glb v10_jak.glb      # main (game's animated eyes)
python3 build_v10.py v9_alt.glb v10_alt.glb      # static painted eyes
python3 shots.py v10_jak.glb shots.png           # posed preview renders
# v15 Jak (main):
python3 subdiv.py v10_jak.glb v10s_jak.glb            # smooth the head (Loop subdivision)
python3 build_v12_jak.py v10s_jak.glb v13s_jak.glb    # eyes fitted to the game's eye meshes
python3 face_reshape.py v13s_jak.glb v15a_jak.glb     # face reshape (launcher look)
python3 finish_normals.py v15a_jak.glb v15b_jak.glb   # smooth shading
python3 inpaint_socket.py v15b_jak.glb v15_jak.glb    # paint out the old eye-socket square
python3 build_dax_v10.py v9_dax.glb v12_dax.glb nolids   # v13 Daxter: mouth line only
python3 build_dax_v10.py v9_dax_alt.glb v10_dax_alt.glb nolids
# v16 high resolution (run on the v15 files from the v15 zip):
pip install ncnn   # CPU Real-ESRGAN; models = the models/ folder of realesrgan-ncnn-vulkan-20220424-ubuntu.zip from the Real-ESRGAN v0.2.5.0 release
export ESRGAN_MODELS=/path/to/models
python3 make_hires.py eichar-lod0.glb v16_jak.glb jak          # main Jak (head already subdivided in v15)
python3 make_hires.py alt_eichar-lod0.glb v16_jak_alt.glb jak --head 1   # static-eyes Jak: head not subdivided yet
python3 make_hires.py sidekick-lod0.glb v16_dax.glb dax
python3 cmp16.py cmp.png old.glb new.glb          # Jak before/after renders (cmp16_dax.py for Daxter)
# v23 Jak (rebuilt from v10; replaces the v15 face steps and the v17-v20 face edits):
python3 subdiv.py v10_jak.glb v10s_jak.glb
python3 build_v12_jak.py v10s_jak.glb v13h_jak.glb --shape hull --round 7   # eye opening follows the outline of the game's eye mesh
SM="--cheek 0 --strength 1.0 --zramp -0.45 -0.15"
python3 face_egg.py v13h_jak.glb f1.glb                                     # egg face: cheek line, round U chin (silhouette-measured). Do NOT use --lift (v22: too strong)
python3 smooth_face.py f1.glb f2.glb $SM --iters 200 --jaw 60               # smooth skin + jaw, recompute head normals
python3 face_egg.py f2.glb f3.glb --drop 0                                  # correct the outline after smoothing
python3 smooth_face.py f3.glb f4.glb $SM --iters 60 --jaw 60
python3 jaw_soften.py f4.glb f4s.glb --iters 120                            # v23: round the jaw/neck crease so the 3/4 and side views have no hard jawline
python3 face_egg.py f4s.glb f5.glb --drop 0 && python3 face_egg.py f5.glb f6.glb --drop 0   # final outline corrections, no smoothing after
python3 face_tex.py f6.glb f7.glb                                           # fill the old socket, soften painted shading (256 px)
python3 make_hires.py f7.glb v23_jak.glb jak                                # subdivide organic parts + 4x textures
# static-eyes Jak (painted eyes stay): same chain from v10_alt.glb without the eye step, face_tex.py --below-eyes at the end
# checking against the video / the user's drawings:
python3 sil_front.py model.glb                         # rendered front silhouette half-width by height next to face_egg's target
FRAME_SCALE=2 python3 overlay_ref.py model.glb frame.png out.png   # lay a front render over a video frame, eyes lined up (FRAME_SCALE=2 for the upscaled video)
python3 cmp_ref.py cmp.png model.glb ref_front.png ref_34a.png ref_34b.png ref_prof.png   # head renders at four angles above reference crops
```

- `skel.py`: Jak's in-game skeleton (joint names and bind positions from the eichar-lod0 rip) and a simple poser.
- `build_v10.py`: face-bone weights (mouth, browL, browR), sleeve weights, and the oval eyelid plates. The eye oval size is set in `EYE` at the top.
- `build_dax_v10.py`: Daxter's mouth line and eyelid plates. Daxter's skeleton (sidekick-lod0) has no jaw bone, so his mouth is static.
- OpenGOAL keeps one mesh per material, so every added part needs its own material entry.
- `rip_eyes.json`: the game's own eye meshes (`programmer_eye_left/right`) for Jak and Daxter, taken from the eichar-lod0 / sidekick-lod0 rips. They share the mod's coordinates.
- `eyelid.py` / `build_v12_jak.py`: Jak's eyelids, built so they always sit in front of the game's eye and tuck under the face skin at their outer edge.
- `face_reshape.py`: smooth reshaping of Jak's lower face (width profile by height, cheeks, chin, nose, lip). Everything from the lower eyelids up is untouched.
- `subdiv.py`, `finish_normals.py`, `inpaint_socket.py`: v15 smoothing, shading and texture clean-up.
- `esrgan.py`: CPU Real-ESRGAN (ncnn) texture upscaler. `realesrgan-x4plus-anime` gave the cleanest result on these textures.
- `make_hires.py`: v16. Subdivides skin/fur/clothes/hair once with open edges pinned and the authored normals interpolated, and upscales every texture 4x.
- `smooth_face.py`: Taubin smoothing of the face skin (mask pins the eye ring, neck cut, ears, brow line; lips and nose tip partly protected) and head normal recompute. v19 runs it with `--cheek 0`; the `--cheek` width-profile option was v17's cheekbone softening and is superseded by `face_u.py`.
- `round_face.py`: v18 experiment, NOT used in v19. Inflating the cheek/jaw zone along the normals while smoothing made the cheeks puffy and lumpy (and it narrowed the jaw, which is the opposite of the video's U). Kept for reference.
- `cmp_ref.py`: renders the head at four angles above reference crops from the launcher video (extract frames with ffmpeg: front ~4.5 s, three-quarter ~3.5 s and ~6.0 s, profile ~7.0 s of the clip).
- `face_u.py`: v19/v20 face shape, superseded by `face_egg.py` (its chin lengthening and neck squeeze made the long V chin the user rejected).
- `build_v12_jak.py --shape hull [--inset 0.004] [--round 7]`: eyelid openings that follow the convex hull of the game's eye mesh (arched top, flat bottom) instead of the v12-v15 superellipse (`--shape oval`, still reproduces v13s exactly).
- `face_tex.py`: face texture clean-up at the original 256 px (fills the empty area inside the ring of eye triangles by diffusion, blends the painted bone shading toward a blur, only inside the face triangles' UV footprint; `--below-eyes` for the static-eyes model).
- `overlay_ref.py`, `measure_face.py`, `cmp_ref.py`, `cmp_clay.py`, `cmp16*.py`: comparison renders. Reference frames come from your launcher video: `ffmpeg -ss 4.5 -i video.mp4 -frames:v 1 frame.png` (front ~4.5 s and ~10-11 s, three-quarter ~3.5 s and ~6.0 s, profile ~7.0 s).
- `face_egg.py`: v21 face shape (replaces `face_u.py`). The width target is the user's cheek line (x=0.187 at y=2.448, 0.170 at y=2.356) down to a half-ellipse round chin; the chin underside and neck are NOT moved (face_u's chin lengthening to y~2.10 plus squeezing the neck top into a wedge is what made the long V of v19/v20), and the lower jaw is only widened, never narrowed. The current width is the rendered silhouette (`sil_front.py`), not vertex positions (those come out ~0.01 narrow after smoothing), so run it again with `--drop 0` after smoothing to correct the outline. Mouth/nose drop ~0.02 (`--drop`), eyelids and everything at/above y=2.40 never move; earrings shift with the local face edge, collar flaps follow.
- `smooth_face.py --zramp A B`: how far back along z the smoothing fades in (default -0.02 0.10 leaves a groove along the jaw line where smoothed and unsmoothed skin meet; v21 uses -0.45 -0.15). `--jaw N` is an extra smoothing pass over the jaw line: keep it small (60-150); 600 spreads the cheeks out past the user's line.
- `sil_front.py`, `overlay_ref.py`: measuring against the video (the video is a low-angle shot, so its chin bottom looks ~0.03 lower than a level view of the same geometry; the profile frames are the reliable chin measure).
- `face_egg.py --lift H` (v22, first pass only): raises the outer jaw underside by up to H (0.08) by |x|, leaving the chin centre in place, so the bottom of the face is a rounded U from the front (a flat underside reads as a squared-off shelf) and the jaw edge rises toward the ear like the user's side curve. The mouth drop is 0.032 at the lip line (the video's mouth line is at y~2.283).
- `overlay_ref.py` iris coordinates: for the 4.5 s frame of the video use 255 350 321.65 348 (1x pixels; found as the dark-iris centroids in the upscaled frame). The defaults in the script (256,343,322,347) are ~5 px too high, which made every earlier overlay ~0.015 off vertically.
- `jaw_soften.py` (v23): local Laplacian relaxation over a band around the jaw underside/lower cheek (y 2.10-2.30, fading out at the lips and ears; chin front weighted 0.5), 120 iterations. The v21 jaw was a bulge sitting proud of the neck with a hard diagonal crease from the ear to the chin and a groove at the neck, which looks fine from the front but reads as a strong jawline in the 3/4 and side views (the user rated v21's 3/4 as 50/50 and the profile as too strong). Rounding the crease fixes that without touching the outline, which is re-corrected afterwards. 40 iterations was too weak to remove the crease; 120 looked right. Higher values were not tried.
- The user's feedback on v22 (and v21's side views): too strong in the jaw and chin. v22's `--lift` raised the jaw underside at the sides, which sharpened the jaw edge; keep `--lift` at 0. In the reference the jaw flows into the neck with no step; the user's lines on the reference show a wide rounded U from the front (half-width ~0.22 at the cheek, bottom near y=2.17 in eye-scaled coordinates, but that frame is shot from below and the user's earlier cheek line caps our width at 0.17).
