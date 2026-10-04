# Render a glb with Blender Workbench through an OpenCV-style pinhole camera.
# usage: python3 brender.py model.glb cams.json outdir [scale] [mode]
#   cams.json: {"name": {"R":3x3,"t":3,"f":px,"W":w,"H":h}}  (Xc = R X + t, x right, y down, z forward)
import bpy, sys, json, mathutils, numpy as np, os
glb_path, cams_path, outdir = sys.argv[1:4]
scale = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
mode = sys.argv[5] if len(sys.argv) > 5 else 'tex'
cams = json.load(open(cams_path))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light = 'STUDIO'
if mode == 'tex':
    sh.color_type = 'TEXTURE'
elif mode == 'flat':
    sh.color_type = 'TEXTURE'; sh.light = 'FLAT'
else:
    sh.color_type = 'SINGLE'; sh.single_color = (0.8, 0.62, 0.5)
sh.show_cavity = False
sc.render.film_transparent = True
try:
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
except Exception as e: print('view transform', e)
sc.render.image_settings.color_mode = 'RGBA'
w = bpy.data.worlds.new('w'); sc.world = w
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float); F = np.diag([1., -1., -1.])
os.makedirs(outdir, exist_ok=True)
for name, c in cams.items():
    R = np.array(c['R'], float); t = np.array(c['t'], float); W, H, f = c['W'], c['H'], c['f']
    sc.render.resolution_x = int(round(W * scale)); sc.render.resolution_y = int(round(H * scale))
    cam.sensor_fit = 'HORIZONTAL'; cam.sensor_width = 36.0; cam.lens = f * 36.0 / W
    cam.clip_start = 0.01; cam.clip_end = 1000
    cx, cy = c.get('cx', W / 2), c.get('cy', H / 2)
    cam.shift_x = -(cx - W / 2) / W; cam.shift_y = (cy - H / 2) / W
    M = np.eye(4); M[:3, :3] = C @ R.T @ F; M[:3, 3] = -C @ R.T @ t
    co.matrix_world = mathutils.Matrix(M.tolist())
    sc.render.filepath = os.path.join(outdir, name + '.png')
    bpy.ops.render.render(write_still=True)
