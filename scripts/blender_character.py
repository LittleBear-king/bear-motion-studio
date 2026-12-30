"""Headless Blender Cycles renderer for the synthetic GNM Body cache.
Optional auditable local reference projections; default procedural character.
"""
import argparse
import hashlib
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
    coord=nodes.new("ShaderNodeAttribute");coord.attribute_name="rest_position"
    coarse=nodes.new("ShaderNodeTexNoise");coarse.inputs["Scale"].default_value=38;coarse.inputs["Detail"].default_value=3
    links.new(coord.outputs["Vector"],coarse.inputs["Vector"])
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
    links.new(coord.outputs["Vector"],micro.inputs["Vector"])
    bump=nodes.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.2;bump.inputs["Distance"].default_value=.00012
    links.new(micro.outputs["Fac"],bump.inputs["Height"]);links.new(bump.outputs["Normal"],b.inputs["Normal"])
    rough=nodes.new("ShaderNodeMapRange");rough.inputs["To Min"].default_value=.38;rough.inputs["To Max"].default_value=.57
    links.new(coarse.outputs["Fac"],rough.inputs["Value"]);links.new(rough.outputs["Result"],b.inputs["Roughness"])
    return m

def fabric(name,color):
    m,b=material(name,color,.8)
    n=m.node_tree.nodes;l=m.node_tree.links
    noise=n.new("ShaderNodeTexNoise");noise.inputs["Scale"].default_value=1100;noise.inputs["Detail"].default_value=1
    tex=n.new("ShaderNodeAttribute");tex.attribute_name="rest_position";l.new(tex.outputs["Vector"],noise.inputs["Vector"])
    bump=n.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.2;bump.inputs["Distance"].default_value=.0002
    l.new(noise.outputs["Fac"],bump.inputs["Height"]);l.new(bump.outputs["Normal"],b.inputs["Normal"])
    return m

def fitted_knit_collar():
    m=fabric("Continuous ribbed charcoal crewneck",(.035,.031,.029))
    n=m.node_tree.nodes;l=m.node_tree.links;b=n.get("Principled BSDF")
    depth=n.new("ShaderNodeAttribute");depth.attribute_name="collar_depth"
    ramp=n.new("ShaderNodeMapRange");ramp.clamp=True
    ramp.inputs["From Min"].default_value=.007
    ramp.inputs["From Max"].default_value=.010
    ramp.inputs["To Min"].default_value=1
    ramp.inputs["To Max"].default_value=0
    l.new(depth.outputs["Fac"],ramp.inputs["Value"])
    mix=n.new("ShaderNodeMixRGB");mix.inputs[1].default_value=(.035,.031,.029,1);mix.inputs[2].default_value=(.024,.022,.020,1)
    l.new(ramp.outputs["Result"],mix.inputs[0]);l.new(mix.outputs[0],b.inputs["Base Color"])
    coord=n.new("ShaderNodeAttribute");coord.attribute_name="rest_position"
    split=n.new("ShaderNodeSeparateXYZ");l.new(coord.outputs["Vector"],split.inputs[0])
    shift=n.new("ShaderNodeMath");shift.operation="ADD";shift.inputs[1].default_value=.016;l.new(split.outputs["Y"],shift.inputs[0])
    angle=n.new("ShaderNodeMath");angle.operation="ARCTAN2";l.new(shift.outputs[0],angle.inputs[0]);l.new(split.outputs["X"],angle.inputs[1])
    freq=n.new("ShaderNodeMath");freq.operation="MULTIPLY";freq.inputs[1].default_value=192;l.new(angle.outputs[0],freq.inputs[0])
    cosine=n.new("ShaderNodeMath");cosine.operation="COSINE";l.new(freq.outputs[0],cosine.inputs[0])
    rib=n.new("ShaderNodeMath");rib.operation="MULTIPLY_ADD";rib.inputs[1].default_value=.5;rib.inputs[2].default_value=.5;l.new(cosine.outputs[0],rib.inputs[0])
    mult=n.new("ShaderNodeMath");mult.operation="MULTIPLY"
    l.new(ramp.outputs["Result"],mult.inputs[0]);l.new(rib.outputs[0],mult.inputs[1])
    bump=n.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.35;bump.inputs["Distance"].default_value=.00032
    old=b.inputs["Normal"].links[0].from_socket
    l.new(old,bump.inputs["Normal"]);l.new(mult.outputs[0],bump.inputs["Height"]);l.new(bump.outputs[0],b.inputs["Normal"])
    return m

def hair_material(natural=False):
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
    if natural:
        info=nodes.new("ShaderNodeHairInfo");ramp=nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color=(.0025,.0016,.001,1)
        ramp.color_ramp.elements[1].color=(.012,.006,.0028,1)
        links.new(info.outputs["Random"],ramp.inputs["Fac"]);links.new(ramp.outputs["Color"],node.inputs["Color"])
        node.inputs["Reflection"].default_value=.27
        node.inputs["Secondary Reflection"].default_value=.22
        node.inputs["Roughness"].default_value=.46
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

def groom(rest,faces,selection,count,rng,brows=False,style="swept",density=None,reference_match=False):
    """Area-weighted barycentric scalp roots; tapered swept curves in model space."""
    tri=rest[faces[selection]]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)
    distribution=area if density is None else area*density[faces[selection]].mean(1)
    refined_part=(density is not None and style=="reference" and not brows)
    if refined_part:
        from hairline import part_field
        _,root_band=part_field(tri.mean(1))
        distribution=distribution*(1+1.1*root_band)
    chosen=rng.choice(len(tri),size=count,p=distribution/distribution.sum())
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
    if not brows and style in {"parted","natural","reference"}:
        # Asymmetric discontinuity at a narrow side part, local guide-clump
        # fields and a shorter temple taper. All strands are native curves.
        part=-.025+.10*(root[:,1]+.02)
        xside=np.tanh((root[:,0]-part)/.008)
        if refined_part:
            signed,band=part_field(root)
            xside=np.tanh(signed/.0048)
        top=np.clip((root[:,2]-1.585)/.11,0,1)
        clump=.5+.5*np.sin(root[:,0]*168+root[:,1]*95+root[:,2]*112)
        sweep=np.stack((xside*(.65+.25*clump),.68+.22*clump,.25-.28*top),axis=1)
        sweep+=rng.normal(0,.12,(count,3))
        length=rng.uniform(.004,.009,count)+top*(.023+.032*clump)*rng.uniform(.82,1.2,count)
        height=.0007+top*(.009+.012*clump)
        flyaway=rng.random(count)<(.007 if style=="reference" else .028)
        length[flyaway]*=1.20
        height[flyaway]*=1.8
        if style in {"natural","reference"}:
            # Shorter crown and temples, irregular curl/stagger; less cap-like volume.
            length*=rng.uniform(.68,.94,count);height*=rng.uniform(.56,.85,count)
            fly=rng.random(count)<.012;height[fly]*=1.34
            sweep+=rng.normal(0,.10,(count,3))
        if style=="reference":
            front=np.clip((-root[:,1]-.015)/.085,0,1)
            # Photographic side-swept fringe: longer at the anterior crown,
            # short temple roots, projected image is used only for hairline.
            sweep[:,1]+=-1.55*front*top
            sweep[:,0]+=.24*front*top
            sweep[:,0]+=.24*np.sin(root[:,0]*198+root[:,1]*120)*top
            sweep[:,1]+=.19*np.cos(root[:,0]*155-root[:,1]*105)*top
            length*=1+.26*front*top
            height*=1+.08*front*top
            if refined_part:
                # Near the part, guide strands along the curved division
                # before sweeping away. Sparse fine crossover fibres break
                # the bright geometric line without removing the part.
                sweep[:,0]*=1-.62*band
                sweep[:,1]+=.42*band
                height*=1-.37*band
                cross=(rng.random(count)<.42*band)&(abs(signed)<.006)
                sweep[cross,0]=-.38*np.sign(signed[cross])+.12
                sweep[cross,1]=.55
                length[cross]=rng.uniform(.009,.022,int(cross.sum()))
                height[cross]=rng.uniform(.002,.006,int(cross.sum()))
            if reference_match:
                # Reference hairstyle: flatter crown, asymmetrically longer
                # front-right fringe, and more pronounced guide-clump variation.
                front_right=front*np.clip((root[:,0]+.025)/.060,0,1)*top
                height*=.72+.10*clump
                length*=.85+.30*front_right
                sweep[:,2]-=.55*front_right
                sweep[:,0]+=.32*front_right
                length*=.84+.24*np.sin(root[:,0]*83-root[:,1]*57+root[:,2]*30)**2
    if not brows and style=="crop":
        top=np.clip((root[:,2]-1.58)/.10,0,1)
        clump=.5+.5*np.sin(root[:,0]*196+root[:,1]*125)
        sweep=np.stack((.3+.25*clump,-.8+.3*clump,.13+.15*clump),axis=1)
        sweep+=rng.normal(0,.24,(count,3))
        length=rng.uniform(.004,.010,count)+top*(.006+.018*clump)*rng.uniform(.7,1.18,count)
        height=.0005+top*(.003+.006*clump)
    if density is not None:
        edge=np.sum(density[face_ids]*w,axis=1)
        length*=.34+.66*edge
        height*=.42+.58*edge
    tangent=sweep-norm*np.sum(sweep*norm,axis=1)[:,None]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-7)
    s=np.linspace(0,1,13 if style in {"natural","reference","crop"} and not brows else 11 if style=="parted" and not brows else 7)[None,:,None]
    h=np.asarray(height).reshape(-1,1,1)
    cross_tangent=np.cross(norm,tangent)
    wiggle=rng.normal(0,.0010 if brows else .0023 if style=="reference" else .0028,count)[:,None,None]*np.sin(s*2*np.pi)
    stride=s
    if refined_part:stride=s**(1+.65*band[:,None,None])
    offsets=norm[:,None,:]*(.00012+h*np.sin(s*np.pi*.8))+tangent[:,None,:]*length[:,None,None]*stride+cross_tangent[:,None,:]*wiggle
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
    p.add_argument("--garment-cache",type=Path,help="Optional separately skinned CC0 clothing cache")
    p.add_argument("--reference-eyes",action="store_true",help="Reference calibrated iris pigment and independent sclera map")
    p.add_argument("--artist-brows",action="store_true",help="Use image-bound native eyebrow guides instead of generic brow fibres")
    p.add_argument("--fitted-collar",action="store_true",help="Continuous fitted ribbed collar on the garment surface")
    p.add_argument("--reference-look",action="store_true",help="Front reference-like lighting, charcoal crewneck shell; portrait only")
    p.add_argument("--shot",choices=("portrait","body"),default="portrait")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--samples",type=int,default=96)
    p.add_argument("--hair",type=int,default=22000)
    p.add_argument("--groom-style",choices=("swept","parted","natural"),default="swept")
    p.add_argument("--cc0-skin",action="store_true",help="Optional audited CC0 diffuse projection")
    p.add_argument("--skin-microtile",action="store_true",help="Optional licensed cheek high-frequency microtile, stable bind space")
    p.add_argument("--photo-scan-detail",type=Path,help="Licensed scan high-frequency normal/height/specularity only, not color or identity")
    p.add_argument("--scan-fit",type=Path,help="Use multi-channel licensed scan shading with matching fitted identity")
    p.add_argument("--photo-fit",type=Path,help="Use the official GNM photo projection")
    p.add_argument("--photo-reference",type=Path,default=Path("assets/reference/front.png"))
    p.add_argument("--photo-map",type=Path,default=Path("assets/reference/photo-body-identity.npz"))
    p.add_argument("--photo-side-fit",type=Path)
    p.add_argument("--photo-side-reference",type=Path)
    p.add_argument("--photo-mattes",type=Path,help="Image-hash-bound authored skin polygons and coherent scalp roots")
    p.add_argument("--photo-groom",choices=("reference","crop"),default="reference")
    p.add_argument("--frame",type=int,default=14)
    p.add_argument("--animation",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--end",type=int)
    p.add_argument("--widescreen",action="store_true")
    p.add_argument("--follow-root",action="store_true",help="Track horizontal GNM root displacement in body shot")
    p.add_argument("--dest",type=Path,default=Path("output/cinematic"))
    a=p.parse_args()
    if a.skin_microtile and not a.photo_scan_detail:p.error("Skin microtile needs licensed photo scan detail")
    if a.reference_eyes and not a.photo_fit:p.error("Reference eyes need exact photo fit")
    if a.artist_brows and not (a.photo_fit and a.photo_mattes):p.error("Artist brows need photo fit and exact reference matte")
    if a.fitted_collar and not a.reference_look:p.error("Fitted collar requires reference look")
    if a.reference_look and (a.shot!="portrait" or a.garment_cache):p.error("Reference look is portrait-only with its own crewneck shell")
    if (a.photo_mattes or a.photo_scan_detail) and not a.photo_fit:p.error("Photo matte/detail requires --photo-fit")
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
    rest_attr=mesh.attributes.new(name="rest_position",type="FLOAT_VECTOR",domain="POINT")
    rest_attr.data.foreach_set("vector",rest.astype(np.float32).ravel())
    for m in build_materials():mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index",material_ids.astype(np.int32))
    scalp_attr=mesh.attributes.new(name="scalp_weight",type="FLOAT",domain="POINT")
    scalp_weights=c["scalp_weight"].copy()
    if a.groom_style in {"parted","natural","reference"}:
        part=-.025+.10*(rest[:,1]+.02)
        gap=np.exp(-.5*((rest[:,0]-part)/.0017)**2)*np.clip((rest[:,2]-1.65)/.025,0,1)
        scalp_weights*=1-.58*gap
    if a.groom_style=="natural":
        threshold=1.545+.101*np.clip((-rest[:,1]+.06)/.20,0,1)
        irregular=.0032*np.sin(77*rest[:,0])+.0014*np.sin(183*rest[:,0]+1.2)
        w=np.clip((rest[:,2]-threshold-irregular+.004)/.008,0,1)
        scalp_weights*=w*w*(3-2*w)
    scalp_attr.data.foreach_set("value",scalp_weights)
    collar_attr=mesh.attributes.new(name="collar_weight",type="FLOAT",domain="POINT")
    collar_attr.data.foreach_set("value",c["collar_weight"])
    mesh.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=bool))
    photo_hair=None;photo_visibility=None
    if sum(map(bool,(a.cc0_skin,a.scan_fit,a.photo_fit)))>1:raise ValueError("Choose a single skin source")
    if a.photo_fit:
        from photo_material import bind_photo
        from scan_material import bind_eyes
        photo_hair,photo_visibility=bind_photo(obj,c,a.photo_fit,a.photo_reference,a.photo_map,a.photo_side_fit,a.photo_side_reference,a.photo_mattes)
        bind_eyes(obj,c,dark=True,reference=(a.photo_fit,a.photo_map,a.photo_reference) if a.reference_eyes else None)
        if a.photo_scan_detail:
            from scan_material import bind_scan
            bind_scan(obj,c,a.photo_scan_detail,detail_only=True,tile_detail=a.skin_microtile)
        # Replace front hairline where the fitted photograph provides evidence.
        th=1.545+.101*np.clip((-rest[:,1]+.06)/.20,0,1)
        zone=(abs(rest[:,2]-th)<.006)&(rest[:,1]<-.025)
        w=photo_visibility*zone
        scalp_weights=scalp_weights*(1-w)+photo_hair*w
        mesh.attributes["scalp_weight"].data.foreach_set("value",np.clip(scalp_weights,0,1).astype(np.float32))
    if a.scan_fit:
        from scan_material import bind_scan, bind_eyes
        bind_scan(obj,c,a.scan_fit)
        bind_eyes(obj,c)
    if a.cc0_skin:
        from apply_cc0_skin import bind_cc0_skin
        print(bind_cc0_skin(obj,c,Path("assets/skin-source/body.npz"),Path("assets/skin-source/skin.jpg"),Path("assets/models/gnm_body.npz")),flush=True)
    # A separate raised knit collar hides the material transition and follows the neck.
    cv=[];cf=[];segments=72
    collar_profile=((1.444,.081,.067),(1.449,.078,.065),(1.458,.074,.065),(1.464,.072,.064)) if a.groom_style=="natural" else ((1.448,.088,.070),(1.455,.082,.071),(1.464,.074,.070),(1.472,.070,.069))
    for height,rx,ry in collar_profile:
        for i in range(segments):
            ang=2*np.pi*i/segments;cv.append((rx*np.cos(ang),-.022+ry*np.sin(ang),height))
    for ring in range(3):
        for i in range(segments):
            j=(i+1)%segments;cf.append((ring*segments+i,ring*segments+j,(ring+1)*segments+j,(ring+1)*segments+i))
    cm=bpy.data.meshes.new("Tailored collar mesh");cm.from_pydata(cv,[],cf);cm.update()
    collar_rest=cm.attributes.new(name="rest_position",type="FLOAT_VECTOR",domain="POINT");collar_rest.data.foreach_set("vector",np.asarray(cv,np.float32).ravel())
    collar=bpy.data.objects.new("Knit collar",cm);bpy.context.collection.objects.link(collar)
    cm.materials.append(fabric("Ribbed collar",(.021,.024,.032) if a.groom_style=="natural" else (.025,.075,.12)))
    collar.modifiers.new("Knit thickness","SOLIDIFY").thickness=.0015
    for poly in cm.polygons:poly.use_smooth=True
    cv=np.asarray(cv,np.float32)
    neck_anchor=np.flatnonzero((rest[:,2]>1.435)&(rest[:,2]<1.475)&(np.abs(rest[:,0])<.085))[::4]
    neck_center=rest[neck_anchor].mean(0)
    rng=np.random.default_rng(2026)
    hmat=hair_material(a.groom_style=="natural")
    if a.reference_look:
        hair_bs=next(n for n in hmat.node_tree.nodes if n.bl_idname=="ShaderNodeBsdfHairPrincipled")
        hair_bs.inputs["Roughness"].default_value=.34
        hair_bs.inputs["Reflection"].default_value=.32
    scalp_ids=c["scalp"]
    if a.groom_style=="natural":
        cent=rest[faces[scalp_ids]].mean(1)
        th=1.545+.101*np.clip((-cent[:,1]+.06)/.20,0,1)
        irregular=.0032*np.sin(77*cent[:,0])+.0014*np.sin(183*cent[:,0]+1.2)
        scalp_ids=scalp_ids[cent[:,2]>=th+irregular-.001]
        skin_tree=mesh.materials[0].node_tree
        cloth_mix=next(l.to_node for l in skin_tree.links if l.from_node.bl_idname=="ShaderNodeAttribute" and l.from_node.attribute_name=="collar_weight")
        cloth_mix.inputs[2].default_value=(.020,.025,.039,1)
        for mat in mesh.materials:
            if mat.name in {"Tech jacket","Technical trousers"}:
                mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=(.020,.025,.039,1)
    density=None
    if a.photo_mattes:
        from hairline import scalp_density
        density=scalp_density(rest)
        # Keep native scalp/ear region; both root probability and tint use the same field.
        valid=np.zeros(len(rest),bool);valid[np.unique(faces[c["scalp"]])]=True
        density*=valid
        scalp_ids=c["scalp"][density[faces[c["scalp"]]].mean(1)>.005]
        tint=.38*density
        if a.photo_groom=="reference":
            from hairline import part_field
            signed,band=part_field(rest)
            # Dense roots absorb light around the part; retain the central
            # skin exposure instead of drawing an opaque stripe on the scalp.
            flank=1-np.exp(-.5*(signed/.0013)**2)
            tint+=.19*density*band*flank
        mesh.attributes["scalp_weight"].data.foreach_set("value",tint.astype(np.float32))
    elif photo_hair is not None:
        selected=np.zeros(len(faces),bool);selected[scalp_ids]=True
        center=rest[faces].mean(1)
        threshold=1.545+.101*np.clip((-center[:,1]+.06)/.20,0,1)
        band=(abs(center[:,2]-threshold)<.006)
        front=(photo_visibility[faces].mean(1)>.65)&band&(center[:,1]<-.025)
        observed=(photo_hair[faces].mean(1)>.40)
        selected[front]=observed[front]
        selected &= material_ids==0
        scalp_ids=np.flatnonzero(selected)
    g=groom(rest,faces,scalp_ids,a.hair,rng,style=a.photo_groom if a.photo_fit else a.groom_style,density=density,reference_match=a.reference_look)
    hair=create_hair("Scalp groom",g,hmat)
    if a.artist_brows:
        from brow_groom import build_brows
        b=build_brows(rest,faces,material_ids,a.photo_fit,a.photo_map,a.photo_mattes,rng)
        print(f"{len(b[0])} image-guided eyebrow fibres",flush=True)
    else:b=groom(rest,faces,c["brows"],180 if a.photo_fit else 1100,rng,brows=True)
    eyebrow=create_hair("Eyebrow strands",b,hmat)
    lashes=None
    if a.groom_style=="natural":
        from eyelash_groom import lash_groom,triangle_frames
        lash=lash_groom(rest,faces,material_ids,rng)
        lash_obj=create_hair("Eyelid-rooted eyelashes",lash,hmat)
        root_f,root_w,offsets,_,_=lash
        frames0=triangle_frames(rest[root_f])
        lash_local=offsets@np.swapaxes(frames0,-1,-2)
        lashes=(lash_obj,root_f,root_w,lash_local)
        print(f"{len(root_f)} eyelid-rooted lashes",flush=True)
    garments=[]
    if a.garment_cache:
        gc=np.load(a.garment_cache,allow_pickle=False)
        if str(gc["character_cache_sha256"])!=hashlib.sha256(a.cache.read_bytes()).hexdigest():
            raise ValueError("Garment/character animation cache mismatch")
        if int(gc["fps"])!=fps:raise ValueError("Garment frame rate mismatch")
        from apply_cc0_skin import validate
        hashes={"shirt":"ee8801d73c466ed9c74d00202a06e6ba6e3494a01a7cea91e226199fffdb6c27",
                "shoes":"8cdcbcb3f489413e8c7a72c1a15e600b52a8aa24b1df9716a040991784a350bd"}
        for name,hash_value in hashes.items():
            tex_path=Path(f"assets/skin-source/{name}.jpg");validate(tex_path,hash_value)
            gr,gv,gf,gu=[gc[name+"_"+key] for key in ("rest","verts","faces","uv")]
            if len(gv)!=len(frames):raise ValueError("Garment frame count mismatch")
            gm=bpy.data.meshes.new(f"CC0 {name} independent geometry");gm.from_pydata(gr.tolist(),[],gf.tolist());gm.update()
            go=bpy.data.objects.new(f"CC0 {name}",gm);bpy.context.collection.objects.link(go)
            layer=gm.uv_layers.new(name="GarmentUV");layer.data.foreach_set("uv",gu.astype(np.float32).ravel())
            ra=gm.attributes.new(name="rest_position",type="FLOAT_VECTOR",domain="POINT");ra.data.foreach_set("vector",gr.astype(np.float32).ravel())
            gm.polygons.foreach_set("use_smooth",np.ones(len(gf),bool))
            mat=fabric(f"CC0 {name} textured fabric",(.035,.04,.055));nodes=mat.node_tree.nodes;links=mat.node_tree.links
            tex=nodes.new("ShaderNodeTexImage");tex.image=bpy.data.images.load(str(tex_path.resolve()),check_existing=True);tex.image.pack()
            uvn=nodes.new("ShaderNodeUVMap");uvn.uv_map=layer.name
            links.new(uvn.outputs["UV"],tex.inputs["Vector"]);links.new(tex.outputs["Color"],nodes.get("Principled BSDF").inputs["Base Color"])
            gm.materials.append(mat);garments.append((gm,gv))
        # Preserve body mesh topology for photo/face and attachment checks. Only
        # hide garment-covered material slots; no claim of cloth collision sim.
        for mat in mesh.materials:
            if mat.name in {"Tech jacket","Technical trousers","Shoes"}:
                n=mat.node_tree.nodes;l=mat.node_tree.links
                transparent=n.new("ShaderNodeBsdfTransparent");l.new(transparent.outputs[0],n.get("Material Output").inputs["Surface"])
        collar.hide_render=True
        mesh.attributes["collar_weight"].data.foreach_set("value",np.zeros(len(rest),np.float32))
        # Preserve skin at the open shirt neckline, hidden below the cloth.
        centroid=rest[faces].mean(1)
        exposed=(material_ids==10)&(centroid[:,2]>1.34)&(centroid[:,2]<1.53)&(abs(centroid[:,0])<.078)&(centroid[:,1]<-.018)
        bodymat=material_ids.astype(np.int32).copy();bodymat[exposed]=0
        mesh.polygons.foreach_set("material_index",bodymat)
        print("Independent CC0 clothing and shoe meshes bound",flush=True)
    if a.reference_look:
        from crewneck import neckline_shell,shell_pose,neck_trim_indices,neck_trim_pose,fitted_band_fields
        edge,t,gf=neckline_shell(rest,faces,material_ids)
        offset=.0022 if a.fitted_collar else .003
        gr=shell_pose(rest,edge,t,gf,offset);gv=np.stack([shell_pose(fr,edge,t,gf,offset) for fr in frames])
        gm=bpy.data.meshes.new("Reference crewneck fitted shell");gm.from_pydata(gr.tolist(),[],gf.tolist());gm.update()
        go=bpy.data.objects.new("Charcoal knit crewneck",gm);bpy.context.collection.objects.link(go)
        attr=gm.attributes.new(name="rest_position",type="FLOAT_VECTOR",domain="POINT");attr.data.foreach_set("vector",gr.ravel())
        gm.polygons.foreach_set("use_smooth",np.ones(len(gf),bool))
        if a.fitted_collar:
            raw=rest[edge[:,0]]*(1-t[:,None])+rest[edge[:,1]]*t[:,None]
            for name,values in (("collar_depth",fitted_band_fields(raw)[0]),):
                gm.attributes.new(name=name,type="FLOAT",domain="POINT").data.foreach_set("value",values)
            gm.materials.append(fitted_knit_collar())
        else:gm.materials.append(fabric("Charcoal knit",(.035,.031,.029)))
        go.modifiers.new("Knit thickness","SOLIDIFY").thickness=.0009 if a.fitted_collar else .0013
        garments.append((gm,gv));collar.hide_render=True
        if not a.fitted_collar:
            ring=neck_trim_indices(gr,edge,t);n=len(ring)
            tr=neck_trim_pose(gr,ring);tv=np.stack([neck_trim_pose(fr,ring) for fr in gv]);tf=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
            tm=bpy.data.meshes.new("Knit neckline band");tm.from_pydata(tr.tolist(),[],tf);tm.update()
            to=bpy.data.objects.new("Crewneck binding",tm);bpy.context.collection.objects.link(to)
            ra=tm.attributes.new(name="rest_position",type="FLOAT_VECTOR",domain="POINT");ra.data.foreach_set("vector",tr.ravel())
            tm.polygons.foreach_set("use_smooth",np.ones(n,bool));tm.materials.append(fabric("Ribbed dark knit collar",(.024,.022,.020)))
            to.modifiers.new("Trim thickness","SOLIDIFY").thickness=.0008;garments.append((tm,tv))
        mesh.attributes["collar_weight"].data.foreach_set("value",np.zeros(len(rest),np.float32))
        centroid=rest[faces].mean(1);above=(material_ids==10)&(centroid[:,2]>1.455+.18*centroid[:,1])
        bodymat=material_ids.copy();bodymat[above]=0
        if a.fitted_collar:
            near=(material_ids==10)&(centroid[:,2]>1.445+.18*centroid[:,1]);bodymat[near]=0
        mesh.polygons.foreach_set("material_index",bodymat.astype(np.int32))
        print(f"Reference crewneck shell: {len(gr)} vertices, {len(gf)} triangles; no cloth dynamics",flush=True)
    # Studio floor; costume is intentionally fully clothed and the shot stays non-explicit.
    floor_z=min(-.009, min(float(v[...,2].min()) for _,v in garments)-.003) if garments else -.009
    profile=[(-30,floor_z),(1.6,floor_z),(1.95,.022),(2.23,.13),(2.47,.35),(2.64,.72),(2.7,1.1),(2.7,8)]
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
        area("Hair rim",(.02,.42,1.91),target,4 if a.photo_fit else 9,.39,(.70,.83,1))
    else:
        target=(0,0,.95)
        area("Softbox key",(-2.8,-3.1,3.4),target,380,3.0,(1,.92,.85))
        area("Softbox fill",(2.6,-2.2,2.0),target,170,3.2,(.78,.88,1))
        area("Rim",(0.0,2.1,3.0),target,280,2.1,(.72,.84,1))
    setup_camera(scene,a.shot)
    if a.shot=="portrait" and a.groom_style=="natural":
        scene.camera.location=(.16,-.95,1.61);focus=Vector((0,-.025,1.58))
        scene.camera.rotation_euler=(focus-scene.camera.location).to_track_quat("-Z","Y").to_euler()
        scene.camera.data.dof.focus_distance=(focus-scene.camera.location).length
        scene.camera.data.dof.aperture_fstop=8
        scene.camera.data.lens=88
    if a.reference_look:
        # Match neutral reference camera and restrained photographic lighting.
        scene.camera.location=(0,-.94,1.61);focus=Vector((0,-.025,1.575))
        scene.camera.rotation_euler=(focus-scene.camera.location).to_track_quat("-Z","Y").to_euler()
        scene.camera.data.dof.use_dof=False;scene.camera.data.lens=82
        bpy.data.lights["Softbox key"].energy=25;bpy.data.lights["Softbox key"].color=(1,.96,.91)
        bpy.data.lights["Softbox fill"].energy=7;bpy.data.lights["Softbox fill"].color=(.91,.95,1)
        bpy.data.lights["Hair rim"].energy=2.5
        bg=floor.data.materials[0].node_tree.nodes.get("Principled BSDF")
        bg.inputs["Base Color"].default_value=(.22,.21,.20,1)
        bg.inputs["Emission Color"].default_value=(.22,.21,.20,1);bg.inputs["Emission Strength"].default_value=.6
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
    scene.view_settings.exposure=-.8 if a.reference_look else -.45
    if a.reference_look:scene.view_settings.look="AgX - Medium High Contrast"
    stable=np.unique(faces[c["scalp"]].ravel())[::4];base=rest[stable]-rest[stable].mean(0)
    correction=None
    if a.photo_fit:
        from oral_clearance import cavity_offset
        correction=cavity_offset(rest,faces,material_ids)
    def pose(i):
        v=frames[i]
        if correction is not None:
            posed=v[stable]-v[stable].mean(0)
            u,_,vt=np.linalg.svd(base.T@posed)
            if np.linalg.det(u@vt)<0:u[:,-1]*=-1
            v=v+correction@(u@vt)
        mesh.vertices.foreach_set("co",v.ravel());mesh.update()
        if root_track is not None:
            for node,initial in follow:node.location=initial+Vector(root_track[i])
        for garment,gv in garments:
            garment.vertices.foreach_set("co",gv[i].ravel());garment.update()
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
        if lashes is not None:
            lash_obj,root_f,root_w,local=lashes
            roots=(v[root_f]*root_w[:,:,None]).sum(1)
            local_frame=triangle_frames(v[root_f])
            pos=(roots[:,None,:]+local@local_frame).astype(np.float32)
            lash_obj.data.attributes["position"].data.foreach_set("vector",pos.ravel())
            lash_obj.data.update_tag()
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
    print(f"Cycles OPTIX; {len(rest)} vertices; {a.hair}+{len(b[0])} brow fibres; {scene.render.resolution_x}x{scene.render.resolution_y}; {a.samples}spp")
if __name__=="__main__":main()
