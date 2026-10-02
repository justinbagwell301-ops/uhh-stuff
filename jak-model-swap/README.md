# Jak & Daxter model swap (OpenGOAL, Jak 1)

`JakDaxter_ModelSwap_OpenGOAL_v14.zip` is the latest installable mod (older versions are kept for comparison; v11 has a bug that hides Daxter's face).

`tools/` rebuilds Jak from the v9 model:

```
pip install pygltflib numpy scipy pillow
cd tools
python3 build_v10.py v9_jak.glb v10_jak.glb      # main (game's animated eyes)
python3 build_v10.py v9_alt.glb v10_alt.glb      # static painted eyes
python3 shots.py v10_jak.glb shots.png           # posed preview renders
python3 build_v12_jak.py v10_jak.glb v13b_jak.glb      # Jak eyes, fitted to the game's eye meshes
python3 face_reshape.py v13b_jak.glb v14_jak.glb      # v14 face reshape (launcher look)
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
