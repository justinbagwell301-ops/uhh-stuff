import bpy, sys, os
src, out = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
d=os.path.dirname(out); os.makedirs(d, exist_ok=True)
for im in bpy.data.images:
    if im.source!='FILE' and im.source!='GENERATED': pass
    name=(im.name.rsplit('.',1)[0] if im.name.lower().endswith('.png') else im.name).replace(' ','_')+'.png'
    p=os.path.join(d,name); im.filepath_raw=p; im.file_format='PNG'
    try: im.save()
    except Exception as e: print('save failed',im.name,e)
bpy.ops.wm.obj_export(filepath=out, export_materials=True, path_mode='STRIP', forward_axis='NEGATIVE_Z', up_axis='Y', export_uv=True, export_normals=True)
