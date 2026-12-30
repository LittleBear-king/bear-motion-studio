"""Geometry-attached fine eyelid lashes for GNM; no fixed world-space cards."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from apply_cc0_skin import weights

def lash_groom(rest,faces,materials,rng):
    face_ids=[];points=[];bary=[];offs=[];radii=[]
    t=np.linspace(0.,1.,7)[:,None]
    for sign in (-1,1):
        iris=np.unique(faces[(materials==3)&(rest[faces].mean(1)[:,0]*sign>0)])
        center=rest[iris].mean(0)
        xyz=rest[faces].mean(1)
        ids=np.flatnonzero((materials==0)&(abs(xyz[:,0]-center[0])<.021)&
                           (abs(xyz[:,2]-center[2])<.015)&(xyz[:,1]<center[1]+.01)&
                           (xyz[:,1]>center[1]-.014))
        tree=BVHTree.FromPolygons(rest.tolist(),faces[ids].tolist(),all_triangles=True)
        for upper,count in ((True,68),(False,25)):
            for u in np.linspace(-.88,.88,count):
                z=center[2]+(1 if upper else -1)*((.0058 if upper else .0040)*np.sqrt(1-u*u)+.0002)
                x=center[0]+u*.0145
                root,n,j,d=tree.find_nearest(Vector((x,center[1]-.0015,z)))
                if j is None or d>.004:continue
                fid=faces[ids[j]];root=np.array(root)
                w=weights(rest[fid],root[None])[0]
                length=rng.uniform(.0035,.0058) if upper else rng.uniform(.0015,.0026)
                length*=.58+.42*np.sqrt(1-u*u)
                curve=np.stack((np.ravel(length*.16*u*t),np.ravel(-length*(.48*t+.32*t*t)),
                                np.ravel((1 if upper else -1)*length*(.65*t+.18*t*t))),axis=1)
                curve[:,1]-=.00008
                face_ids.append(fid);bary.append(w);points.append(root);offs.append(curve)
                radii.append(np.ravel(rng.uniform(.000016,.000022)*(1-.85*t)))
    if len(face_ids)<80:raise ValueError("Not enough valid eyelid roots")
    return np.array(face_ids),np.array(bary),np.array(offs,np.float32),np.array(radii,np.float32),np.array(points)

def triangle_frames(tris):
    e1=tris[:,1]-tris[:,0];e2=tris[:,2]-tris[:,0]
    e1/=np.maximum(np.linalg.norm(e1,axis=1,keepdims=True),1e-9)
    n=np.cross(e1,e2);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
    e2=np.cross(n,e1)
    return np.stack((e1,e2,n),axis=1)
