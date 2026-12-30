"""Extract exact Blender-space mesh and corner UV from licensed source GLB."""
import argparse
import hashlib
from pathlib import Path
import bpy
import numpy as np

SOURCE_SHA="402b8a8ac9f03232e6d64b5962929703a069daf99d3c49ac8eb0e48bedc9c576"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("assets/scan-source/LeePerrySmith.glb"))
    p.add_argument("--dest",type=Path,default=Path("assets/scan-source/mesh.npz"))
    a=p.parse_args()
    if hashlib.sha256(a.source.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError("Unexpected source GLB")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(a.source.resolve()))
    objects=[o for o in bpy.context.scene.objects if o.type=="MESH"]
    if len(objects)!=1:raise ValueError("Expected one scan mesh")
    o=objects[0];o.data.calc_loop_triangles()
    v=np.array([o.matrix_world @ p.co for p in o.data.vertices])
    f=np.array([p.vertices[:] for p in o.data.loop_triangles])
    uv=np.array([[o.data.uv_layers.active.data[i].uv[:] for i in p.loops] for p in o.data.loop_triangles])
    if v.shape!=(9279,3) or f.shape!=(17684,3) or uv.shape!=(17684,3,2) or not np.isfinite(uv).all():raise ValueError("Scan topology mismatch")
    a.dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.dest,vertices=v,faces=f,uv=uv)
    print(v.shape,f.shape,uv.shape)
if __name__=="__main__":main()
