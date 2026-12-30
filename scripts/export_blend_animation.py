"""Bake a viewable editable Blender scene from one GNM performance cache.
The mesh vertices match every integer frame. Hair and collar use rigid
region-following transforms in this editor asset; offline renderer is more exact.
"""
import argparse
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector
from blender_character import blender_space

def rigid_transform(source,target):
    sc=source.mean(0);tc=target.mean(0)
    u,_,vt=np.linalg.svd((source-sc).T@(target-tc))
    r=u@vt
    if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@vt
    M=np.eye(4);M[:3,:3]=r.T;M[:3,3]=tc-r.T@sc
    return Matrix(M.tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scene",type=Path,default=Path("output/cinematic-zh-check/body.blend"))
    p.add_argument("--cache",type=Path,default=Path("assets/character-zh-cache.npz"))
    p.add_argument("--source-frame",type=int,default=54)
    p.add_argument("--audio",type=Path,default=Path("output/kokoro.wav"))
    p.add_argument("--no-audio",action="store_true")
    p.add_argument("--follow-root",action="store_true")
    p.add_argument("--dest",type=Path,default=Path("output/cinematic-zh-check/body-animation.blend"))
    a=p.parse_args()
    c=np.load(a.cache,allow_pickle=False);v=blender_space(c["verts"]);rest=blender_space(c["rest"])
    fps=int(c["fps"]);n=len(v)
    bpy.ops.wm.open_mainfile(filepath=str(a.scene.resolve()))
    obj=bpy.data.objects["Bear synthetic performer"];mesh=obj.data
    if len(mesh.vertices)!=v.shape[1]:raise ValueError("Scene/cache vertex count mismatch")
    mesh.vertices.foreach_set("co",v[0].ravel());mesh.update()
    if mesh.shape_keys:raise RuntimeError("Expected fresh source scene")
    obj.shape_key_add(name="Basis")
    for i in range(1,n):
        k=obj.shape_key_add(name=f"GNM_frame_{i+1:04d}",from_mix=False)
        k.data.foreach_set("co",v[i].ravel());k.slider_min=0;k.slider_max=1
        for frame,value in ((i,0),(i+1,1),(i+2,0)):
            k.value=value;k.keyframe_insert(data_path="value",frame=frame)
    if mesh.shape_keys.animation_data and mesh.shape_keys.animation_data.action:
        action=mesh.shape_keys.animation_data.action
        # 4.5 action slot API may expose the legacy fcurves for single-slot actions.
        if hasattr(action,"fcurves"):
            for fc in action.fcurves:
                for key in fc.keyframe_points:key.interpolation="LINEAR"
    scalp=np.unique(c["faces"][c["scalp"]].ravel())[::4]
    neck=np.flatnonzero((rest[:,2]>1.435)&(rest[:,2]<1.475)&(np.abs(rest[:,0])<.085))[::4]
    for name,ids in (("Scalp groom",scalp),("Eyebrow strands",scalp),("Knit collar",neck)):
        node=bpy.data.objects.get(name)
        if node is None:continue
        node.rotation_mode="QUATERNION"
        for i in range(n):
            node.matrix_world=rigid_transform(v[a.source_frame,ids],v[i,ids])
            for prop in ("location","rotation_quaternion","scale"):
                node.keyframe_insert(data_path=prop,frame=i+1)
    scene=bpy.context.scene;scene.frame_start=1;scene.frame_end=n;scene.render.fps=fps
    if a.follow_root:
        if "translation" not in c:raise ValueError("Camera root tracking needs a translation cache")
        track=blender_space(c["translation"]).copy();track[:,2]=0
        track-=track[a.source_frame]
        for node in scene.objects:
            if node.type not in {"CAMERA","LIGHT"}:continue
            initial=node.location.copy()
            for i,delta in enumerate(track):
                node.location=initial+Vector(delta)
                node.keyframe_insert(data_path="location",frame=i+1)
    if not a.no_audio and a.audio.is_file():
        seq=scene.sequence_editor_create()
        data=getattr(seq,"strips",None)
        if data is None:data=seq.sequences
        data.new_sound("Mandarin voice",str(a.audio.resolve()),channel=1,frame_start=1)
    # Independent integer-frame evaluation of the baked shape-key animation.
    errors=[]
    for i in sorted(set([0,n//2,n-1])):
        scene.frame_set(i+1);bpy.context.view_layer.update()
        evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        actual=np.empty(v.shape[1]*3,dtype=np.float32);evaluated.vertices.foreach_get("co",actual)
        err=float(np.max(np.abs(actual.reshape(-1,3)-v[i])))
        errors.append((i+1,err));obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
        if err>2e-5:raise RuntimeError(f"Baked mesh mismatch at frame {i+1}: {err}")
    scene.frame_set(1)
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.dest.resolve()))
    print(f"Baked {n} frames at {fps}fps, vertex max absolute errors {errors}; {a.dest}")
if __name__=="__main__":main()
