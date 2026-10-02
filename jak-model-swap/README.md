# Jak & Daxter model swap (OpenGOAL, Jak 1)

`JakDaxter_ModelSwap_OpenGOAL_v18.zip` is the latest installable mod: v16 (v15's models with 4x textures and subdivided skin, fur and clothes) with Jak's face rounded to match the launcher video (older versions are kept for comparison; v11 has a bug that hides Daxter's face).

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
# v17 softer Jak face (run on the v16 Jak files):
python3 smooth_face.py v16_jak.glb v17_jak.glb
python3 smooth_face.py v16_jak_alt.glb v17_jak_alt.glb
python3 cmp_clay.py cmp.png old.glb new.glb       # textured + untextured head renders
# v18 round face (replaces the v17 step; run on the v16 Jak files):
python3 round_face.py v16_jak.glb v18_jak.glb
python3 round_face.py v16_jak_alt.glb v18_jak_alt.glb --puff 0.00015 --taper 1.0 --final 120   # static-eyes Jak: rougher mesh, lighter settings
python3 cmp_ref.py cmp.png model.glb ref_front.png ref_34a.png ref_34b.png ref_prof.png      # head renders (front, 35, 60, 90 deg) above reference crops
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
- `smooth_face.py`: v17. Reshapes the face width profile (narrower cheekbone peak, fuller lower cheeks and jaw, `--cheek` sets how much, default 1.6) and then low-pass smooths the face skin (Taubin, no shrinkage). A mask pins the eye ring (so the eyelids still fit), the neck cut, ears, brow line, and mostly the lips and nose tip. Head normals are recomputed. A plain Laplacian/curvature flow on the cheeks was tried first and made the face gaunt, so don't use one.
- `round_face.py`: v18, replaces `smooth_face.py` for the shipped models. Inflates the cheek/jaw/chin zone along the vertex normal while Taubin-smoothing it (pressure + smoothing), then eases the jaw width in (`--taper`) and runs a final smoothing pass, and softens the face skin's painted shading in the texture (`--tex-amount`, only the texels the face triangles use, lips and nose tip excluded). The eye ring, neck cut, ears and brow line are pinned/faded by a mask, so the eyelids still fit. Strength is `--puff` x `--iters`: 0.0007 made chubby pouches, 0.0002 was too mild, 0.0004 matched the video best. Lip protection must stay soft (a hard step makes pouches around the mouth).
- `cmp_ref.py`: renders the head at four angles above reference crops from the launcher video (extract frames with ffmpeg: front ~4.5 s, three-quarter ~3.5 s and ~6.0 s, profile ~7.0 s of the clip).
