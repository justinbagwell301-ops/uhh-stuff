# Jak & Daxter model swap (OpenGOAL, Jak 1)

`JakDaxter_ModelSwap_OpenGOAL_v20.zip` is the latest installable mod: v16 (v15's models with 4x textures and subdivided skin, fur and clothes) with Jak's face smoothed and reshaped so the cheek edge follows the line the user drew (no poke-out), a rounded U jaw and chin, and his eyes given the game eye's flat-bottom shape. Older versions are kept for comparison: v11 hides Daxter's face; v17, v18 and v19's face edits are dead ends (see below).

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
# v20 Jak (rebuilt from v10; replaces the v15 face steps and the v17/v18/v19 face edits):
python3 subdiv.py v10_jak.glb v10s_jak.glb
python3 build_v12_jak.py v10s_jak.glb v13h_jak.glb --shape hull --round 7   # eye opening follows the outline of the game's eye mesh
python3 face_u.py v13h_jak.glb f1.glb                                       # U-shaped, longer lower face measured from the video; collar follows
python3 smooth_face.py f1.glb f2.glb --cheek 0 --strength 1.0 --iters 200   # smooth the face skin, recompute head normals
python3 face_tex.py f2.glb f3.glb                                           # fill the old socket, soften painted shading (run at 256 px)
python3 make_hires.py f3.glb v20_jak.glb jak                                # subdivide organic parts + 4x textures
# static-eyes Jak (painted eyes stay): same chain from v10_alt.glb without the eye step
python3 subdiv.py v10_alt.glb v10s_alt.glb && python3 face_u.py v10s_alt.glb b1.glb && python3 smooth_face.py b1.glb b2.glb --cheek 0 --strength 1.0 --iters 200
python3 face_tex.py b2.glb b3.glb --below-eyes && python3 make_hires.py b3.glb v20_jak_alt.glb jak
# checking against the video:
python3 overlay_ref.py model.glb frame.png out.png     # lay a front render over a video frame, eyes lined up (iris centres as args), to compare outlines
python3 measure_face.py model.glb                      # measured face half-width by height next to face_u's target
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
- `face_u.py`: v19/v20 face shape. In v20 the width target (`TGT_W`) is the cheek line the user drew on the renders (half-width 0.187 at y=2.44, 0.17 at y=2.356, never wider than at the eyes) with a gentle taper into a rounded chin; v19's target came from measuring the video's frames and widened the cheeks to ~0.226, which the user rejected. When the user draws or states where an edge should be, use that instead of inferring from the video. Measures the model's own half-width by height, then re-maps the width toward the target, lengthens the lower face (nose/mouth/chin down by up to ~0.1) and moves the teeth and brows with it, shifts the earrings rigidly with the local face edge, and carries the collar flaps along. The widening curve exponent must stay >=1 near the centre line or the chin pinches into a ridge. Eyelids and everything at or above y=2.40 inside |x|<0.19 never move. `--width` and `--length` scale the effect.
- `build_v12_jak.py --shape hull [--inset 0.004] [--round 7]`: eyelid openings that follow the convex hull of the game's eye mesh (arched top, flat bottom) instead of the v12-v15 superellipse (`--shape oval`, still reproduces v13s exactly).
- `face_tex.py`: face texture clean-up at the original 256 px (fills the empty area inside the ring of eye triangles by diffusion, blends the painted bone shading toward a blur, only inside the face triangles' UV footprint; `--below-eyes` for the static-eyes model).
- `overlay_ref.py`, `measure_face.py`, `cmp_ref.py`, `cmp_clay.py`, `cmp16*.py`: comparison renders. Reference frames come from your launcher video: `ffmpeg -ss 4.5 -i video.mp4 -frames:v 1 frame.png` (front ~4.5 s and ~10-11 s, three-quarter ~3.5 s and ~6.0 s, profile ~7.0 s).
