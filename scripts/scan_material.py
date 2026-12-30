"""Art-directed scan-derived skin shading for a fitted GNM character."""
import hashlib
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from apply_cc0_skin import weights, validate
from blender_character import blender_space

ROOT=Path("assets/scan-source")
HASHES={
 "Map-COL.jpg":"e976d73b31407f8d0967412bf468019ed26a5d5a32cf5811aabff7e816458a65",
 "Map-SPEC.jpg":"cbb96b60e355b804d9b6c7338372d13ec8cc7adf664f50a00a3d32c66afd293a",
 "Infinite-Level_02_Tangent_SmoothUV.jpg":"36925e51ad9b324b94e8faf4692da1b4132809f2762bb8d5bd549ffd215d4ca6",
 "scan-detail-band.png":"b0bd6db5bbcec25d9014efb1ecb6993a23af4c335bd6d0114225a40264a5c80b",
 "scan-color-detail.png":"2b12ae4c1c137b5c5aa3f9d923e9e4984a8ef063cab89bec27c2cd8d1cf4cd70",
}

def bind_scan(obj,cache,fit_path,model_path=Path("assets/models/gnm_body.npz"),detail_only=False):
    for name,sha in HASHES.items():validate(ROOT/name,sha)
    validate(model_path,"262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353")
    fit=np.load(fit_path,allow_pickle=False);src=np.load(ROOT/"mesh.npz",allow_pickle=False)
    if str(fit["source_mesh_sha256"])!=hashlib.sha256((ROOT/"mesh.npz").read_bytes()).hexdigest():
        raise ValueError("Scan/fit mesh mismatch")
    if not detail_only and not np.allclose(fit["identity"],cache["identity"],atol=1e-7):
        raise ValueError("Scan fit and character identity mismatch")
    sv=src["vertices"]*float(fit["source_scale"])+fit["source_shift"]
    tri=src["faces"];uvs=src["uv"]
    head=sv[tri][:,:,2].min(1)>1.43
    tri=tri[head];uvs=uvs[head]
    bvh=BVHTree.FromPolygons(sv.tolist(),tri.tolist(),all_triangles=True)
    r=blender_space(cache["rest"]).astype(float);faces=cache["faces"]
    chosen=np.flatnonzero((cache["materials"]==0)&(r[faces][:,:,2].min(1)>1.45))
    dist=[];uv=np.full((len(faces),3,2),.5,np.float32);confidence=np.zeros(len(r),np.float32)
    for f in chosen:
        xyz=r[faces[f]]
        _,_,j,d=bvh.find_nearest(Vector(xyz.mean(0)))
        if j is None:raise ValueError("No matching source triangle")
        w=weights(sv[tri[j]],xyz);uv[f]=w@uvs[j];dist.append(d)
        fade=np.clip((.014-d)/.010,0,1)*np.clip((xyz[:,2]-1.485)/.032,0,1)
        for k,vi in enumerate(faces[f]):confidence[vi]=max(confidence[vi],fade[k])
    m=np.load(model_path,allow_pickle=False);names=list(m["vertex_group_names"])
    excluded=("left_orbital_region","right_orbital_region","left_infraorbital_region","right_infraorbital_region",
              "eye_sockets","left_brow_region","right_brow_region","upper_lip_region","lower_lip_region")
    mask=np.max(m["vertex_groups"][[names.index(n) for n in excluded]],axis=0)>.05
    ids=np.flatnonzero(mask);kd=KDTree(len(ids))
    for i in ids:kd.insert(Vector(r[i]),int(i))
    kd.balance()
    for i in np.flatnonzero(confidence):
        d=kd.find(Vector(r[i]))[2];fade=np.clip(d/.012,0,1)
        confidence[i]*=fade*fade*(3-2*fade)
    if np.max(confidence[mask])>1e-6:raise RuntimeError("Protected face zones changed")
    mesh=obj.data
    actual=np.empty(len(mesh.loops),dtype=np.int32);mesh.loops.foreach_get("vertex_index",actual)
    if not np.array_equal(actual.reshape(-1,3),faces):raise ValueError("Scene topology mismatch")
    layer=mesh.uv_layers.new(name="Licensed_head_scan_projected");layer.data.foreach_set("uv",uv.ravel())
    attr=mesh.attributes.new(name="scan_projection_confidence",type="FLOAT",domain="POINT");attr.data.foreach_set("value",confidence)
    mat=mesh.materials[0];nodes=mat.node_tree.nodes;links=mat.node_tree.links
    coord=nodes.new("ShaderNodeUVMap");coord.uv_map=layer.name
    masknode=nodes.new("ShaderNodeAttribute");masknode.attribute_name=attr.name
    def texture(name,linear):
        n=nodes.new("ShaderNodeTexImage");n.label=name;n.image=bpy.data.images.load(str((ROOT/name).resolve()),check_existing=True)
        if linear:n.image.colorspace_settings.name="Non-Color"
        n.extension="CLIP";links.new(coord.outputs["UV"],n.inputs["Vector"]);return n
    def strength(mult):
        n=nodes.new("ShaderNodeMath");n.operation="MULTIPLY";n.inputs[1].default_value=mult
        links.new(masknode.outputs["Fac"],n.inputs[0]);return n.outputs[0]
    if not detail_only:
        ramp=next(n for n in nodes if n.bl_idname=="ShaderNodeValToRGB")
        old=next(l for l in links if l.from_node==ramp);socket=old.to_socket;links.remove(old)
        col=texture("Map-COL.jpg",False);mix=nodes.new("ShaderNodeMixRGB")
        links.new(strength(.18),mix.inputs[0]);links.new(ramp.outputs["Color"],mix.inputs[1]);links.new(col.outputs["Color"],mix.inputs[2])
        # Transfer scan texture variation without transferring baked broad shading.
        dt=texture("scan-color-detail.png",True)
        scale=nodes.new("ShaderNodeVectorMath");scale.operation="SCALE";scale.inputs["Scale"].default_value=.62;links.new(dt.outputs["Color"],scale.inputs[0])
        bias=nodes.new("ShaderNodeVectorMath");bias.operation="ADD";bias.inputs[1].default_value=(.69,.69,.69);links.new(scale.outputs["Vector"],bias.inputs[0])
        variation=nodes.new("ShaderNodeMixRGB");variation.blend_type="MULTIPLY"
        links.new(strength(.86),variation.inputs[0]);links.new(mix.outputs[0],variation.inputs[1]);links.new(bias.outputs["Vector"],variation.inputs[2]);links.new(variation.outputs[0],socket)
    bs=nodes.get("Principled BSDF")
    bs.inputs["Subsurface Weight"].default_value=.11;bs.inputs["Subsurface Scale"].default_value=.0027
    # Source tangent map uses projected UV tangent frame. Small confidence
    # strength and high-frequency-only height reduce shape mismatch artifacts.
    normal=nodes.new("ShaderNodeNormalMap");normal.uv_map=layer.name
    links.new(strength(.10 if detail_only else .24),normal.inputs["Strength"])
    links.new(texture("Infinite-Level_02_Tangent_SmoothUV.jpg",True).outputs["Color"],normal.inputs["Color"])
    detail=nodes.new("ShaderNodeBump");detail.inputs["Distance"].default_value=.0011 if detail_only else .00065
    links.new(strength(.65),detail.inputs["Strength"]);links.new(normal.outputs["Normal"],detail.inputs["Normal"])
    links.new(texture("scan-detail-band.png",True).outputs["Color"],detail.inputs["Height"])
    old_bump=next(n for n in nodes if n.bl_idname=="ShaderNodeBump" and n!=detail)
    old_bump.inputs["Strength"].default_value=.16
    links.new(detail.outputs["Normal"],old_bump.inputs["Normal"])
    # The specular map is not roughness. Use a deliberately art-directed
    # scalar specularity remap and leave roughness separate.
    spec=texture("Map-SPEC.jpg",True);remap=nodes.new("ShaderNodeMapRange")
    remap.inputs["To Min"].default_value=.23;remap.inputs["To Max"].default_value=.48
    links.new(spec.outputs["Color"],remap.inputs["Value"])
    specmix=nodes.new("ShaderNodeMixRGB");specmix.inputs[1].default_value=(.42,.42,.42,1)
    links.new(strength(.75),specmix.inputs[0]);links.new(remap.outputs["Result"],specmix.inputs[2]);links.new(specmix.outputs[0],bs.inputs["Specular IOR Level"])
    print({"detail_only":detail_only,"scan_faces":len(chosen),"projected_median_mm":float(np.median(dist)*1000),
           "projected_p95_mm":float(np.quantile(dist,.95)*1000),"blend_vertices":int(np.count_nonzero(confidence)),
           "protected_vertices":len(ids),"source_detail":"1024 diffuse, normal, specular; 4096 high-pass height",
           "scope":"CC BY 3.0 scan-derived art-directed shading; not calibrated measured PBR or scan identity reproduction"},flush=True)

def iris_texture(dark=False):
    """Original deterministic radial iris pigment pattern, packed into blend."""
    n=768
    y,x=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
    rad=np.sqrt(x*x+y*y);theta=np.arctan2(y,x)
    # Several irregular angular bands and radial furrows; avoid repeated stripes.
    fibers=.40*np.sin(93*theta+3*np.sin(17*theta)+10*rad)
    fibers+=.25*np.sin(151*theta-18*rad+2*np.cos(27*theta))
    fibers+=.15*np.sin(47*theta+8*np.sin(rad*15))
    fibers+=.12*np.sin(231*theta+rad*41)
    rings=.13*np.sin(rad*67+6*np.sin(theta*18))
    inner=np.exp(-((rad-.44)/.18)**2)
    pig=np.clip(.5+fibers+rings,.02,.98)
    rgb=np.stack([.040+.085*pig+.043*inner,.022+.047*pig+.022*inner,.012+.018*pig+.008*inner],axis=-1)
    # Dark near the inner pupil edge and a thin limbal ring.
    limbal=np.clip((1.02-rad)/.13,0,1)**.62
    shading=.25+.75*limbal;rgb*=shading[...,None];rgb[rad<.24]=(.005,.004,.003)
    if dark:rgb*=np.array([.43,.39,.32])
    pixels=np.concatenate((rgb,np.ones((n,n,1))),axis=-1).astype(np.float32)
    img=bpy.data.images.new("Original radial hazel iris",n,n,alpha=True,float_buffer=False)
    img.colorspace_settings.name="Linear Rec.709";img.pixels.foreach_set(pixels.ravel());img.pack()
    return img

def bind_eyes(obj,cache,dark=False):
    """Map the original radial shader separately onto each native iris surface."""
    mesh=obj.data;r=blender_space(cache["rest"]);f=cache["faces"];ids=cache["materials"]
    uv=np.full((len(f),3,2),.5,np.float32)
    for sign in (-1,1):
        pick=(ids==3)&(r[f].mean(1)[:,0]*sign>0)
        if not np.any(pick):raise ValueError("Missing iris mesh")
        vi=np.unique(f[pick]);points=r[vi][:,[0,2]]
        center=(points.min(0)+points.max(0))/2;scale=np.maximum(points.max(0)-points.min(0),1e-5)
        uv[pick]=(r[f[pick]][:,:,[0,2]]-center)/scale+.5
    layer=mesh.uv_layers.new(name="Original_iris_radial");layer.data.foreach_set("uv",uv.ravel())
    m=mesh.materials[3];n=m.node_tree.nodes;l=m.node_tree.links
    coord=n.new("ShaderNodeUVMap");coord.uv_map=layer.name
    tex=n.new("ShaderNodeTexImage");tex.image=iris_texture(dark);l.new(coord.outputs["UV"],tex.inputs["Vector"]);l.new(tex.outputs["Color"],n.get("Principled BSDF").inputs["Base Color"])
    n.get("Principled BSDF").inputs["Roughness"].default_value=.30
    s=mesh.materials[2].node_tree.nodes.get("Principled BSDF")
    s.inputs["Base Color"].default_value=(.53,.49,.46,1)
    s.inputs["Roughness"].default_value=.23
    print("Original radial iris maps bound to both iris surfaces; sclera adjusted",flush=True)
