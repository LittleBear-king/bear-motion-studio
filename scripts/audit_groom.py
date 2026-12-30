"""Headless Blender inspection of actual posed native curves (not animation collision)."""
import argparse
from pathlib import Path
import json
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

def audit(path):
    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()))
    obj=bpy.data.objects['Bear synthetic performer']
    v=np.empty(len(obj.data.vertices)*3,np.float32);obj.data.vertices.foreach_get('co',v);v=v.reshape(-1,3)
    fs=[tuple(p.vertices) for p in obj.data.polygons if p.material_index==0 and len(p.vertices)==3]
    tree=BVHTree.FromPolygons(v.tolist(),fs,all_triangles=True)
    # Rest head center is only used to orient the nearest-triangle normal; this
    # approximation is appropriate for the fixed portrait shots, not head flips.
    center=Vector((0.,-.035,1.610))
    roots=[];inside=0;checked=0;strands=0
    for name in ('Scalp groom','Elevated accent fibres'):
        o=bpy.data.objects.get(name)
        if o is None:continue
        curves=o.data
        count=len(curves.curves);strands+=count
        pos=np.empty(len(curves.points)*3,np.float32);curves.attributes['position'].data.foreach_get('vector',pos)
        if len(curves.points)%count:raise ValueError('unexpected nonuniform curve topology')
        pos=pos.reshape(count,-1,3)
        for strand in pos[::23]:
            for j,xyz in enumerate(strand):
                point=Vector(xyz);loc,n,_,dist=tree.find_nearest(point)
                if loc is None:raise ValueError('no outer-skin nearest triangle')
                if n.dot(loc-center)<0:n=-n
                signed=n.dot(point-loc)
                if j==0:roots.append(dist*1000)
                else:
                    checked+=1
                    if signed<-.0001:inside+=1
    q=np.quantile(roots,[0,.5,.95,1]).tolist()
    return {'strand_count':strands,'sampled_roots':len(roots),'root_distance_mm_min_med_p95_max':q,
            'sampled_nonroot_points':checked,'signed_inside_proxy_lt_minus_0p1mm':inside}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('blend',type=Path,nargs='+');p.add_argument('--dest',type=Path,required=True);a=p.parse_args()
    r={str(x):audit(x) for x in a.blend};a.dest.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
