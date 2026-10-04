import bpy, numpy as np, sys, math
src,out,ang=sys.argv[-3],sys.argv[-2],float(sys.argv[-1])
d=np.load(src); V=d['V']; F=d['F']
bpy.ops.wm.read_factory_settings(use_empty=True)
me=bpy.data.meshes.new('h'); me.from_pydata(V.tolist(),[],F.tolist()); me.update()
ob=bpy.data.objects.new('h',me); bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active=ob; ob.select_set(True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(ang), island_margin=0.006, area_weight=0.0, correct_aspect=True, scale_to_bounds=True)
bpy.ops.object.mode_set(mode='OBJECT')
uv=np.zeros((len(me.loops),2)); me.uv_layers.active.data.foreach_get('uv',uv.ravel())
lv=np.zeros(len(me.loops),int); me.loops.foreach_get('vertex_index',lv)
assert len(me.polygons)==len(F) and (lv.reshape(-1,3)==F).all()
np.save(out,uv.reshape(-1,3,2)); print('ok')
