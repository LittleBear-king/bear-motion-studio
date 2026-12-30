"""Headless Blender Cycles renderer for the synthetic GNM Body cache.
All grooming and materials are original procedural art, not a scan or a likeness.
"""
import argparse
from pathlib import Path
import math
import bpy
import numpy as np
from mathutils import Vector

def blender_space(v):
    return np.stack((v[...,0],-v[...,2],v[...,1]),axis=-1)

def material(name,color,roughness=.45,sss=0,transmission=0,ior=1.45):
    m=bpy.data.materials.new(name);m.use_nodes=True
    bs=m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value=(*color,1)
    bs.inputs["Roughness"].default_value=roughness
    bs.inputs["IOR"].default_value=ior
    bs.inputs["Subsurface Weight"].default_value=sss
    bs.inputs["Subsurface Radius"].default_value=(1,.35,.2)
    bs.inputs["Subsurface Scale"].default_value=.004
    bs.inputs["Transmission Weight"].default_value=transmission
    return m,bs

def skin():
    m,b=material("Skin / procedural albedo + SSS",(.36,.185,.124),.46,.14)
    nodes=m.node_tree.nodes; links=m.node_tree.links
    coord=nodes.new("ShaderNodeTexCoord")
    coarse=nodes.new("ShaderNodeTexNoise");coarse.inputs["Scale"].default_value=38;coarse.inputs["Detail"].default_value=3
    links.new(coord.outputs["Object"],coarse.inputs["Vector"])
    ramp=nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position=.22;ramp.color_ramp.elements[0].color=(.21,.084,.057,1)
    ramp.color_ramp.elements[1].position=.80;ramp.color_ramp.elements[1].color=(.37,.185,.115,1)
    links.new(coarse.outputs["Fac"],ramp.inputs[0])
    mask=nodes.new("ShaderNodeAttribute");mask.attribute_name="scalp_weight"
    mix=nodes.new("ShaderNodeMixRGB");mix.blend_type="MIX";mix.inputs[2].default_value=(.022,.011,.008,1)
    links.new(mask.outputs["Fac"],mix.inputs[0]);links.new(ramp.outputs["Color"],mix.inputs[1])
    collar=nodes.new("ShaderNodeAttribute");collar.attribute_name="collar_weight"
    cloth=nodes.new("ShaderNodeMixRGB");cloth.inputs[2].default_value=(.025,.075,.12,1)
    links.new(collar.outputs["Fac"],cloth.inputs[0]);links.new(mix.outputs[0],cloth.inputs[1]);links.new(cloth.outputs[0],b.inputs["Base Color"])
    micro=nodes.new("ShaderNodeTexNoise");micro.inputs["Scale"].default_value=1050;micro.inputs["Detail"].default_value=2
    links.new(coord.outputs["Object"],micro.inputs["Vector"])
    bump=nodes.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.2;bump.inputs["Distance"].default_value=.00012
    links.new(micro.outputs["Fac"],bump.inputs["Height"]);links.new(bump.outputs["Normal"],b.inputs["Normal"])
    rough=nodes.new("ShaderNodeMapRange");rough.inputs["To Min"].default_value=.38;rough.inputs["To Max"].default_value=.57
    links.new(coarse.outputs["Fac"],rough.inputs["Value"]);links.new(rough.outputs["Result"],b.inputs["Roughness"])
    return m

def fabric(name,color):
    m,b=material(name,color,.8)
    n=m.node_tree.nodes;l=m.node_tree.links
    noise=n.new("ShaderNodeTexNoise");noise.inputs["Scale"].default_value=1100;noise.inputs["Detail"].default_value=1
    tex=n.new("ShaderNodeTexCoord");l.new(tex.outputs["Object"],noise.inputs["Vector"])
    bump=n.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.2;bump.inputs["Distance"].default_value=.0002
    l.new(noise.outputs["Fac"],bump.inputs["Height"]);l.new(bump.outputs["Normal"],b.inputs["Normal"])
    return m

def hair_material():
    m=bpy.data.materials.new("Hair / melanin fibre BSDF");m.use_nodes=True
    nodes=m.node_tree.nodes;links=m.node_tree.links
    output=nodes.get("Material Output")
    node=nodes.new("ShaderNodeBsdfHairPrincipled")
    node.model="HUANG"
    node.parametrization="COLOR"
    node.inputs["Color"].default_value=(.007,.003,.0018,1)
    node.inputs["Reflection"].default_value=.30
    node.inputs["Secondary Reflection"].default_value=.30
    node.inputs["Roughness"].default_value=.44
    if "Random Color" in node.inputs:node.inputs["Random Color"].default_value=.17
    if "Random Roughness" in node.inputs:node.inputs["Random Roughness"].default_value=.12
    links.new(node.outputs[0],output.inputs["Surface"])
    return m

def build_materials():
    return [skin(),material("Lips",(.29,.09,.082),.37,.09)[0],material("Sclera",(.70,.68,.63),.16)[0],
        material("Iris",(.065,.032,.014),.25)[0],material("Pupil",(.005,.004,.003),.15)[0],
        material("Cornea",(.95,.95,.95),.035,0,1,1.376)[0],material("Teeth",(.77,.74,.63),.30,.02)[0],
        material("Gums",(.32,.08,.09),.47,.08)[0],material("Tongue",(.39,.11,.13),.37,.08)[0],
        material("Oral cavity",(.045,.009,.012),.62)[0],fabric("Tech jacket",(.025,.075,.12)),
        fabric("Technical trousers",(.025,.075,.12)),material("Shoes",(.018,.024,.035),.64)[0],
        material("Scalp / hair root shadow",(.033,.017,.012),.64)[0]]

def groom(rest,faces,selection,count,rng,brows=False,style="swept"):
    """Area-weighted barycentric scalp roots; tapered swept curves in model space."""
    tri=rest[faces[selection]]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)
    chosen=rng.choice(len(tri),size=count,p=area/area.sum())
    face_ids=faces[selection[chosen]]
    uv=rng.random((count,2));q=np.sqrt(uv[:,0]);w=np.stack((1-q,q*(1-uv[:,1]),q*uv[:,1]),axis=1)
    root=np.sum(rest[face_ids]*w[:,:,None],axis=1)
    norm=cross[chosen]/area[chosen,None]
    if brows:
        # Thin brow fibre strip. Surface normals always face outward toward camera.
        outward=np.tile([0,-1,0],(count,1))
    else:
        outward=root-np.array([0,0,1.61])
    norm*=np.where(np.sum(norm*outward,axis=1)>0,1,-1)[:,None]
    if brows:
        sweep=np.stack((np.where(root[:,0]>0,1.,-1.),np.zeros(count),np.ones(count)*.22),axis=1)
        length=rng.uniform(.0025,.005,count)
        height=.00032
    else:
        # Short side-swept top, cropped sides. No image-based hair or private material.
        sweep=np.tile([.68,.82,.32],(count,1))
        sweep[:,0]+=rng.normal(0,.16,count)
        sweep[:,1]+=rng.normal(0,.12,count)
        side=np.clip((root[:,2]-1.57)/.12,0,1)
        clump=.5+.5*np.sin(root[:,0]*116+root[:,1]*72+root[:,2]*93)
        length=rng.uniform(.005,.014,count)+side*(.008+.025*clump)*rng.uniform(.75,1.2,count)
        height=.0008+side*(.005+.010*clump)
    if not brows and style=="parted":
        # Asymmetric discontinuity at a narrow side part, local guide-clump
        # fields and a shorter temple taper. All strands are native curves.
        part=-.025+.10*(root[:,1]+.02)
        xside=np.tanh((root[:,0]-part)/.008)
        top=np.clip((root[:,2]-1.585)/.11,0,1)
        clump=.5+.5*np.sin(root[:,0]*168+root[:,1]*95+root[:,2]*112)
        sweep=np.stack((xside*(.65+.25*clump),.68+.22*clump,.25-.28*top),axis=1)
        sweep+=rng.normal(0,.12,(count,3))
        length=rng.uniform(.004,.009,count)+top*(.023+.032*clump)*rng.uniform(.82,1.2,count)
        height=.0007+top*(.009+.012*clump)
        flyaway=rng.random(count)<.028
        length[flyaway]*=1.20
        height[flyaway]*=1.8
    tangent=sweep-norm*np.sum(sweep*norm,axis=1)[:,None]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-7)
    s=np.linspace(0,1,11 if style=="parted" and not brows else 7)[None,:,None]
    h=np.asarray(height).reshape(-1,1,1)
    cross_tangent=np.cross(norm,tangent)
    wiggle=rng.normal(0,.0010 if brows else .0028,count)[:,None,None]*np.sin(s*2*np.pi)
    offsets=norm[:,None,:]*(.00012+h*np.sin(s*np.pi*.8))+tangent[:,None,:]*length[:,None,None]*s+cross_tangent[:,None,:]*wiggle
    # Taper radius at tip; independent strand variability.
    radii=rng.uniform(.000023,.000038,count)[:,None]*(1-.86*s[:,:,0])
    return face_ids,w,offsets.astype(np.float32),radii.astype(np.float32),root

def create_hair(name,g,mat):
    f,w,offsets,radii,roots=g
    curve=bpy.data.hair_curves.new(name);curve.add_curves([offsets.shape[1]]*len(f))
    positions=(roots[:,None,:]+offsets).astype(np.float32)
    curve.attributes["position"].data.foreach_set("vector",positions.ravel())
    attr=curve.attributes.get("radius") or curve.attributes.new(name="radius",type="FLOAT",domain="POINT")
    attr.data.foreach_set("value",radii.ravel())
    curve.materials.append(mat)
    obj=bpy.data.objects.new(name,curve);bpy.context.collection.objects.link(obj)
    return obj

def area(name,loc,target,energy,size,color):
    d=bpy.data.lights.new(name,"AREA");d.energy=energy;d.shape="DISK";d.size=size;d.color=color
    o=bpy.data.objects.new(name,d);bpy.context.collection.objects.link(o)
    o.location=loc;o.rotation_euler=(Vector(target)-o.location).to_track_quat("-Z","Y").to_euler()
    return o

def setup_camera(scene,shot):
    data=bpy.data.cameras.new("Cinematic camera");cam=bpy.data.objects.new("Cinematic camera",data);bpy.context.collection.objects.link(cam)
    if shot=="portrait":
        cam.location=(.22,-.80,1.60);target=(0,-.025,1.57);data.lens=78
        data.dof.use_dof=True;data.dof.focus_distance=(cam.location-Vector(target)).length;data.dof.aperture_fstop=9.0
    else:
        cam.location=(.45,-4.45,1.15);target=(0,0,.86);data.lens=44
    cam.rotation_euler=(Vector(target)-cam.location).to_track_quat("-Z","Y").to_euler()
    scene.camera=cam

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,default=Path("assets/character-cache.npz"))
    p.add_argument("--shot",choices=("portrait","body"),default="portrait")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--samples",type=int,default=96)
    p.add_argument("--hair",type=int,default=22000)
    p.add_argument("--groom-style",choices=("swept","parted"),default="swept")
    p.add_argument("--cc0-skin",action="store_true",help="Optional audited CC0 diffuse projection")
    p.add_argument("--frame",type=int,default=14)
    p.add_argument("--animation",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--end",type=int)
    p.add_argument("--widescreen",action="store_true")
    p.add_argument("--follow-root",action="store_true",help="Track horizontal GNM root displacement in body shot")
    p.add_argument("--dest",type=Path,default=Path("output/cinematic"))
    a=p.parse_args()
    c=np.load(a.cache,allow_pickle=False)
    rest=blender_space(c["rest"]);frames=blender_space(c["verts"]);faces=c["faces"]
    material_ids=c["materials"];fps=int(c["fps"])
    if not (0<=a.frame<len(frames)):raise ValueError("Invalid frame")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine="CYCLES";scene.cycles.device="GPU";scene.cycles.samples=a.samples;scene.cycles.use_denoising=True
    pref=bpy.context.preferences.addons["cycles"].preferences;pref.compute_device_type="OPTIX";pref.refresh_devices()
    optix=[d for d in pref.devices if d.type=="OPTIX"]
    if not optix:raise RuntimeError("No NVIDIA OptiX device")
    for device in pref.devices:device.use=device.type=="OPTIX"
    scene.cycles.max_bounces=8
    scene.render.resolution_x=a.size;scene.render.resolution_y=a.size if a.shot=="portrait" and not a.widescreen else int(a.size*9/16)//2*2
    scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG";scene.render.fps=fps
    scene.world=bpy.data.worlds.new("Studio ambience");scene.world.use_nodes=True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.12,.16,.23,1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value=.24
    mesh=bpy.data.meshes.new("GNM Body 37k");mesh.from_pydata(rest.tolist(),[],faces.tolist());mesh.update()
    obj=bpy.data.objects.new("Bear synthetic performer",mesh);bpy.context.collection.objects.link(obj)
    for m in build_materials():mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index",material_ids.astype(np.int32))
    scalp_attr=mesh.attributes.new(name="scalp_weight",type="FLOAT",domain="POINT")
    scalp_weights=c["scalp_weight"].copy()
    if a.groom_style=="parted":
        part=-.025+.10*(rest[:,1]+.02)
        gap=np.exp(-.5*((rest[:,0]-part)/.0017)**2)*np.clip((rest[:,2]-1.65)/.025,0,1)
        scalp_weights*=1-.58*gap
    scalp_attr.data.foreach_set("value",scalp_weights)
    collar_attr=mesh.attributes.new(name="collar_weight",type="FLOAT",domain="POINT")
    collar_attr.data.foreach_set("value",c["collar_weight"])
    mesh.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=bool))
    if a.cc0_skin:
        from apply_cc0_skin import bind_cc0_skin
        print(bind_cc0_skin(obj,c,Path("assets/skin-source/body.npz"),Path("assets/skin-source/skin.jpg"),Path("assets/models/gnm_body.npz")),flush=True)
    # A separate raised knit collar hides the material transition and follows the neck.
    cv=[];cf=[];segments=72
    for height,rx,ry in ((1.448,.088,.070),(1.455,.082,.071),(1.464,.074,.070),(1.472,.070,.069)):
        for i in range(segments):
            ang=2*np.pi*i/segments;cv.append((rx*np.cos(ang),-.022+ry*np.sin(ang),height))
    for ring in range(3):
        for i in range(segments):
            j=(i+1)%segments;cf.append((ring*segments+i,ring*segments+j,(ring+1)*segments+j,(ring+1)*segments+i))
    cm=bpy.data.meshes.new("Tailored collar mesh");cm.from_pydata(cv,[],cf);cm.update()
    collar=bpy.data.objects.new("Knit collar",cm);bpy.context.collection.objects.link(collar)
    cm.materials.append(fabric("Ribbed collar",(.025,.075,.12)))
    collar.modifiers.new("Knit thickness","SOLIDIFY").thickness=.0015
    for poly in cm.polygons:poly.use_smooth=True
    cv=np.asarray(cv,np.float32)
    neck_anchor=np.flatnonzero((rest[:,2]>1.435)&(rest[:,2]<1.475)&(np.abs(rest[:,0])<.085))[::4]
    neck_center=rest[neck_anchor].mean(0)
    rng=np.random.default_rng(2026)
    hmat=hair_material()
    g=groom(rest,faces,c["scalp"],a.hair,rng,style=a.groom_style)
    hair=create_hair("Scalp groom",g,hmat)
    b=groom(rest,faces,c["brows"],1100,rng,brows=True)
    eyebrow=create_hair("Eyebrow strands",b,hmat)
    # Studio floor; costume is intentionally fully clothed and the shot stays non-explicit.
    profile=[(-30,-.009),(1.6,-.009),(1.95,.022),(2.23,.13),(2.47,.35),(2.64,.72),(2.7,1.1),(2.7,8)]
    fv=[(x,y,z) for y,z in profile for x in (-30,30)]
    ff=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(profile)-1)]
    fm=bpy.data.meshes.new("Curved studio cyclorama");fm.from_pydata(fv,[],ff);fm.update()
    floor=bpy.data.objects.new("Curved studio cyclorama",fm);bpy.context.collection.objects.link(floor)
    for poly in fm.polygons:poly.use_smooth=True
    floor.data.materials.append(material("Cyclorama",(.025,.037,.055),.8)[0])
    if a.shot=="portrait":
        target=(0,0,1.57)
        area("Softbox key",(-.52,-.62,1.93),target,34,.65,(1,.91,.81))
        area("Softbox fill",(.58,-.42,1.65),target,12,.7,(.83,.91,1))
        area("Hair rim",(.02,.42,1.91),target,9,.39,(.70,.83,1))
    else:
        target=(0,0,.95)
        area("Softbox key",(-2.8,-3.1,3.4),target,380,3.0,(1,.92,.85))
        area("Softbox fill",(2.6,-2.2,2.0),target,170,3.2,(.78,.88,1))
        area("Rim",(0.0,2.1,3.0),target,280,2.1,(.72,.84,1))
    setup_camera(scene,a.shot)
    if a.shot=="portrait" and a.widescreen:scene.camera.data.lens=43
    root_track=None
    if a.follow_root:
        if a.shot!="body" or "translation" not in c:raise ValueError("Root tracking needs a body shot and translation cache")
        root_track=blender_space(c["translation"]).copy();root_track[:,2]=0
        scene.camera.location=(3.1,-3.3,1.35)
        scene.camera.rotation_euler=(Vector((0,0,.91))-scene.camera.location).to_track_quat("-Z","Y").to_euler()
        scene.camera.data.lens=43
    follow=[(o,o.location.copy()) for o in scene.objects if o.type in {"CAMERA","LIGHT"}]
    scene.view_settings.view_transform="AgX"
    scene.view_settings.exposure=-.45
    stable=np.unique(faces[c["scalp"]].ravel())[::4];base=rest[stable]-rest[stable].mean(0)
    def pose(i):
        v=frames[i];mesh.vertices.foreach_set("co",v.ravel());mesh.update()
        if root_track is not None:
            for node,initial in follow:node.location=initial+Vector(root_track[i])
        # Keep the garment and hair attached to their corresponding posed region.
        current_neck=v[neck_anchor].mean(0)
        un,_,vtn=np.linalg.svd((rest[neck_anchor]-neck_center).T@(v[neck_anchor]-current_neck))
        rn=un@vtn
        if np.linalg.det(rn)<0:un[:,-1]*=-1;rn=un@vtn
        cm.vertices.foreach_set("co",((cv-neck_center)@rn+current_neck).astype(np.float32).ravel());cm.update()
        posed=v[stable]-v[stable].mean(0)
        u,_,vt=np.linalg.svd(base.T@posed)
        r=u@vt
        if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@vt
        for hair_obj,guide in ((hair,g),(eyebrow,b)):
            f,w,offsets,_,_=guide
            roots=(v[f]*w[:,:,None]).sum(1)
            pos=(roots[:,None,:]+offsets@r).astype(np.float32)
            hair_obj.data.attributes["position"].data.foreach_set("vector",pos.ravel());hair_obj.data.update_tag()
        bpy.context.view_layer.update()
    a.dest.mkdir(parents=True,exist_ok=True)
    if a.animation:
        for i in range(a.start, len(frames) if a.end is None else a.end):
            pose(i);scene.frame_set(i+1);scene.render.filepath=str((a.dest/f"frame_{i:04d}.png").resolve())
            bpy.ops.render.render(write_still=True)
            print(f"Rendered {i+1}/{len(frames)}",flush=True)
    else:
        pose(a.frame);scene.render.filepath=str((a.dest/f"{a.shot}.png").resolve());bpy.ops.render.render(write_still=True)
        bpy.ops.wm.save_as_mainfile(filepath=str((a.dest/f"{a.shot}.blend").resolve()))
    print(f"Cycles OPTIX; {len(rest)} vertices; {a.hair}+1100 fibres; {scene.render.resolution_x}x{scene.render.resolution_y}; {a.samples}spp")
if __name__=="__main__":main()
