import bpy, sys, mathutils
glbs=sys.argv[1].split(','); out=sys.argv[2]; mode=sys.argv[3] if len(sys.argv)>3 else 'clay'
for gi,glb in enumerate(glbs):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    sc=bpy.context.scene; sc.render.engine='BLENDER_WORKBENCH'
    sh=sc.display.shading; sh.light='STUDIO'
    if mode=='clay': sh.color_type='SINGLE'; sh.single_color=(0.8,0.6,0.48)
    else: sh.color_type='TEXTURE'
    sc.render.resolution_x=500; sc.render.resolution_y=500
    sc.world=bpy.data.worlds.new('w')
    cam=bpy.data.cameras.new('c'); cam.lens=135; co=bpy.data.objects.new('c',cam); sc.collection.objects.link(co); sc.camera=co
    tg=mathutils.Vector((0,-0.2,2.40))
    for name,(dx,dy,dz) in {'f':(0,-1,0.05),'q':(0.8,-0.75,0.05),'s':(1,-0.05,0.0),'l':(0.5,-0.85,-0.35)}.items():
        d=mathutils.Vector((dx,dy,dz)).normalized(); co.location=tg+d*3.2
        co.rotation_euler=(tg-co.location).to_track_quat('-Z','Y').to_euler()
        sc.render.filepath=f'{out}_{gi}_{name}.png'; bpy.ops.render.render(write_still=True)
