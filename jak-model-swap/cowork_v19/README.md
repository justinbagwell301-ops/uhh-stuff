# Cowork v19 (for reference)

`JakDaxter_ModelSwap_OpenGOAL_v19_HD_cowork.zip` and `tools/` are the build and scripts from the
Cowork task "Continue 2.txt work". Its v19 changes v18's lower face with four broad, symmetric
controls (`tools/lowface.py`, `field3`): the jaw swings about 0.175 rad up and forward around the
game's mouth joint, the lower face moves 0.03 m forward, and the jaw is 0.03 m wider per side at
mouth height. Its head-pose tracker is `tk.py`, `anchors.py` and `run_track.py`. Those tracked
poses were not saved.

It was superseded by v20 (`../v20_fit/`). Compared on the same video frames, the Cowork v19 moves
the mouth toward the nose and pushes the lips forward, which the video doesn't show. v20 keeps the
mouth in place and matches the traced outlines about twice as closely. The method for exporting the
change to the Blender OBJ (`make_v19_obj.py`, an affine OBJ-to-game map recovered from texture
coordinates) is reused in `../v20_fit/py/make_obj.py`.
