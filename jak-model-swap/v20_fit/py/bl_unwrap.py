# Blender: smart-UV-project head + eyelid plates into one atlas. usage: blender python bl_unwrap.py split.npz out.npz
import bpy, bmesh, numpy as np, sys, math
src,out=sys.argv[-2:]
d=np.load(src)
bpy.ops.wm.read_factory_settings(use_empty=True)
V=np.r_[d['Vh'],d['Ve']]; F=np.r_[d['Fh'],d['Fe']+len(d['Vh'])]
me=bpy.data.meshes.new('h'); me.from_pydata(V.tolist(),[],F.tolist()); me.update()
ob=bpy.data.objects.new('h',me); bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active=ob; ob.select_set(True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(float(sys.argv[-3]) if len(sys.argv)>3 else 66), island_margin=0.004, area_weight=0.0, correct_aspect=True, scale_to_bounds=True)
bpy.ops.object.mode_set(mode='OBJECT')
uv=np.zeros((len(me.loops),2)); me.uv_layers.active.data.foreach_get('uv',uv.ravel())
assert len(me.polygons)==len(F)
lv=np.zeros(len(me.loops),int); me.loops.foreach_get('vertex_index',lv)
UV=uv.reshape(-1,3,2); LV=lv.reshape(-1,3)
assert (LV==F).all(), 'loop order differs'
np.save(out,UV); print('ok',UV.shape)
