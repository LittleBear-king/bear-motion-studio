"""Experimental CC0 MakeHuman diffuse texture transfer to one GNM face.

Head only. Nearest-surface UV projection after explicit bounding registration;
not a scan, identity match or physically-calibrated material. The original
procedural skin, SSS, geometry and distinct mouth/eye materials are retained.
"""
import argparse
import hashlib
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from blender_character import blender_space

BODY_SHA="1532b7045fb2e4cf24e48248ee395f487d245a7658bdfe56d7838dfd72851b5d"
SKIN_SHA="f1bd85f571f2b7d95f03e44ddfca8212b7b86b34c0a859dea9027ba4e8d3dfe8"

def validate(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f"Unexpected source asset: {path.name}")

def weights(triangle,points):
    edge=(triangle[1:]-triangle[0]).T
    a=np.linalg.lstsq(edge,(points-triangle[0]).T,rcond=None)[0].T
    w=np.column_stack((1-a.sum(axis=1),a))
    w=np.maximum(w,0)
    return w/w.sum(axis=1,keepdims=True)

def bind_cc0_skin(obj,c,source_body,source_albedo,model_path):
    validate(source_body,BODY_SHA);validate(source_albedo,SKIN_SHA)
    validate(model_path,"262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353")
    src=np.load(source_body,allow_pickle=False);c=c;model=np.load(model_path,allow_pickle=False)
    source=src["skin_v"][1].astype(float);quads=src["skin_faces"];quad_uv=src["skin_uv"]
    rest=blender_space(c["rest"]).astype(float);faces=c["faces"];skin=c["materials"]==0
    selected=skin&(rest[faces][:,:,2].min(1)>1.45)
    ids=np.flatnonzero(selected);vi=np.unique(faces[ids])
    source_head=source[source[:,2]>1.49];target_head=rest[vi]
    # Explicit anisotropic bounds registration. No identity-specific landmark claim.
    smin,smax=source_head.min(0),source_head.max(0)
    tmin,tmax=target_head.min(0),target_head.max(0)
    scale=(tmax-tmin)/(smax-smin);shift=(tmax+tmin-scale*(smax+smin))/2
    sv=source*scale+shift
    head_quads=quads[source[quads][:,:,2].min(1)>1.40]
    head_uv=quad_uv[source[quads][:,:,2].min(1)>1.40]
    tri=np.concatenate([head_quads[:,[0,1,2]],head_quads[:,[0,2,3]]]);uv_tri=np.concatenate([head_uv[:,[0,1,2]],head_uv[:,[0,2,3]]])
    tree=BVHTree.FromPolygons(sv.tolist(),tri.tolist(),all_triangles=True)
    uv=np.full((len(faces),3,2),.5,np.float32);confidence=np.zeros(len(rest),np.float32);distances=[]
    for f in ids:
        points=rest[faces[f]];result=tree.find_nearest(Vector(points.mean(0)))
        if result is None or result[2] is None:continue
        location,normal,j,distance=result
        w=weights(sv[tri[j]],points)
        uv[f]=w@uv_tri[j];distances.append(distance)
        # Keep procedural base dominant on uncertain surface matches and the neckline.
        fade=np.clip((.018-distance)/.012,0,1)
        neck=np.clip((points[:,2]-1.45)/.025,0,1)
        for k,vertex in enumerate(faces[f]):
            confidence[vertex]=max(confidence[vertex],.67*fade*neck[k])
    if len(distances)!=len(ids) or not np.isfinite(uv).all():raise RuntimeError("Projection incomplete")
    # Nearest-surface projection cannot register eyelid/mouth fold topology.
    # Protect those semantic zones and feather the boundary rather than
    # allow inside-eye/lip colors to bleed onto external skin.
    names=list(model["vertex_group_names"])
    protected=("left_orbital_region","right_orbital_region","left_infraorbital_region",
               "right_infraorbital_region","left_brow_region","right_brow_region",
               "eye_sockets","upper_lip_region","lower_lip_region")
    mask=np.max(model["vertex_groups"][[names.index(x) for x in protected]],axis=0)>.05
    points=np.flatnonzero(mask)
    kd=KDTree(len(points))
    for i in points:kd.insert(Vector(rest[i]),int(i))
    kd.balance()
    for i in vi:
        d=kd.find(Vector(rest[i]))[2]
        fade=np.clip(d/.018,0,1)
        confidence[i]*=fade*fade*(3-2*fade)
    confidence*=.72
    if np.max(confidence[mask])>1e-6:raise RuntimeError("Protected region not excluded")
    mesh=obj.data
    actual=np.empty(len(mesh.loops),dtype=np.int32);mesh.loops.foreach_get("vertex_index",actual)
    if not np.array_equal(actual.reshape(-1,3),faces):raise ValueError("Scene topology mismatch")
    layer=mesh.uv_layers.new(name="CC0_makehuman_head_projected")
    layer.data.foreach_set("uv",uv.ravel())
    attr=mesh.attributes.new(name="cc0_projection_weight",type="FLOAT",domain="POINT");attr.data.foreach_set("value",confidence)
    m=mesh.materials[0];tree=m.node_tree;nodes=tree.nodes;links=tree.links
    ramp=next(n for n in nodes if n.bl_idname=="ShaderNodeValToRGB");link=next(l for l in links if l.from_node==ramp)
    destination=link.to_socket;links.remove(link)
    tex=nodes.new("ShaderNodeTexImage");tex.image=bpy.data.images.load(str(source_albedo.resolve()),check_existing=True);tex.image.pack();tex.extension="CLIP"
    uv_node=nodes.new("ShaderNodeUVMap");uv_node.uv_map=layer.name;links.new(uv_node.outputs["UV"],tex.inputs["Vector"])
    mask_node=nodes.new("ShaderNodeAttribute");mask_node.attribute_name=attr.name
    mix=nodes.new("ShaderNodeMixRGB");links.new(mask_node.outputs["Fac"],mix.inputs[0]);links.new(ramp.outputs["Color"],mix.inputs[1]);links.new(tex.outputs["Color"],mix.inputs[2]);links.new(mix.outputs[0],destination)
    return {"projected_faces":len(ids),"median_surface_distance_m":float(np.median(distances)),
           "p95_surface_distance_m":float(np.quantile(distances,.95)),"source_image":str(tuple(tex.image.size)),
           "nonzero_blend_vertices":int(np.count_nonzero(confidence)),"max_blend":float(confidence.max()),"protected_vertices":int(mask.sum()),
           "scope":"approximate CC0 diffuse texture transfer; no measured PBR, identity, or scan fidelity"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source-body",type=Path,default=Path("assets/skin-source/body.npz"))
    p.add_argument("--source-albedo",type=Path,default=Path("assets/skin-source/skin.jpg"))
    p.add_argument("--cache",type=Path,default=Path("assets/character-zh-cache.npz"))
    p.add_argument("--model",type=Path,default=Path("assets/models/gnm_body.npz"))
    p.add_argument("--scene",type=Path,default=Path("output/cinematic-zh-check/portrait.blend"))
    p.add_argument("--dest",type=Path,default=Path("output/cc0-skin/portrait.blend"))
    p.add_argument("--size",type=int,default=1200);p.add_argument("--samples",type=int,default=96)
    a=p.parse_args()
    if a.scene.resolve()==a.dest.resolve():raise ValueError("Preserve source scene")
    bpy.ops.wm.open_mainfile(filepath=str(a.scene.resolve()))
    obj=bpy.data.objects["Bear synthetic performer"]
    c=np.load(a.cache,allow_pickle=False)
    report=bind_cc0_skin(obj,c,a.source_body,a.source_albedo,a.model)
    # Source texture is diffuse artistic albedo, no invented measured normal or roughness.
    scene=bpy.context.scene;scene.render.resolution_x=scene.render.resolution_y=a.size
    scene.cycles.samples=a.samples
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    scene.render.filepath=str(a.dest.with_suffix(".png").resolve())
    bpy.ops.wm.save_as_mainfile(filepath=str(a.dest.resolve()))
    bpy.ops.render.render(write_still=True)
    print(report)
if __name__=="__main__":main()
