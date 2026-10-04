import bpy, sys, os
src, out = sys.argv[1], sys.argv[2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
os.makedirs(os.path.dirname(out), exist_ok=True)
bpy.ops.wm.obj_export(filepath=out, export_materials=True, path_mode='COPY', forward_axis='NEGATIVE_Z', up_axis='Y', export_uv=True, export_normals=True)
