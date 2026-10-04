# Jak & Daxter model swap (OpenGOAL, Jak 1)

`JakDaxter_ModelSwap_OpenGOAL_v26_HD.zip` is the latest installable mod: v25 with the neck lump removed, a smooth rounded jaw, the chin and fuller lower cheeks matched to the video, and the side-view camera tracking corrected (`v26_side_by_side.mp4`; Blender previews in `..._blender_preview.zip`). `JakDaxter_ModelSwap_OpenGOAL_v25_HD.zip` was v24 reworked after the in-game recordings to look like the PS3 video: video-sized eye openings with the video's dark lid shadow, dark brows, and a new head texture whose shading (darker jaw and neck) is measured from the video; `INSTALL_STATIC_EYES.bat` installs a version with eyes placed exactly as in the video (no blinking). `v25_side_by_side.mp4` compares every tracked frame. `JakDaxter_ModelSwap_OpenGOAL_v24_HD.zip` was v23 with the game's animated eyes (blinking, looking around), with v23's painted eyes included as the alternate. `JakDaxter_ModelSwap_OpenGOAL_v23_HD.zip` is v22 with the brows measured against the video: shorter, thicker, level). `JakDaxter_ModelSwap_OpenGOAL_v22_HD.zip` was v21 with the collar measured section by section around the neck and a slimmer neck; `v22_side_by_side.mp4` compares it). `JakDaxter_ModelSwap_OpenGOAL_v21_HD.zip` was v20 plus a neck, lower collar front, swept-back hair and slimmer ears, all fitted to the PS3 launcher video; `v21_side_by_side.mp4` compares it). `JakDaxter_ModelSwap_OpenGOAL_v20_HD.zip` is the previous one (v18 HD head with the lower face refitted to the PS3 launcher video; see `v20_fit/HANDOFF.md`; the Cowork v19 is kept in `cowork_v19/`). `JakDaxter_ModelSwap_OpenGOAL_v16.zip` is the latest from the earlier pipeline (high resolution; v15 is the lower-resolution fallback) (older versions are kept for comparison; v11 has a bug that hides Daxter's face).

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
```

- `skel.py`: Jak's in-game skeleton (joint names and bind positions from the eichar-lod0 rip) and a simple poser.
- `build_v10.py`: face-bone weights (mouth, browL, browR), sleeve weights, and the oval eyelid plates. The eye oval size is set in `EYE` at the top.
- `build_dax_v10.py`: Daxter's mouth line and eyelid plates. Daxter's skeleton (sidekick-lod0) has no jaw bone, so his mouth is static.
- OpenGOAL keeps one mesh per material, so every added part needs its own material entry.
- `rip_eyes.json`: the game's own eye meshes (`programmer_eye_left/right`) for Jak and Daxter, taken from the eichar-lod0 / sidekick-lod0 rips. They share the mod's coordinates.
- `eyelid.py` / `build_v12_jak.py`: Jak's eyelids, built so they always sit in front of the game's eye and tuck under the face skin at their outer edge.
- `face_reshape.py`: smooth reshaping of Jak's lower face (width profile by height, cheeks, chin, nose, lip). Everything from the lower eyelids up is untouched.
- `subdiv.py`, `finish_normals.py`, `inpaint_socket.py`: v15 smoothing, shading and texture clean-up.

v16 (high resolution) pipeline:
```
python3 subdiv_all.py v10_jak.glb v10h_jak.glb 2 1     # head x2, everything else x1 (Loop)
python3 build_v12_jak.py v10h_jak.glb v13h_jak.glb
python3 face_reshape.py v13h_jak.glb v16a_jak.glb
python3 finish_normals.py v16a_jak.glb v16b_jak.glb
python3 inpaint_socket.py v16b_jak.glb v16_jak.glb
```
- `psarc.py`: unpacks PS3 .psarc archives (used to check the Collection's menu: it's a pre-rendered image sequence, no 3D model).
