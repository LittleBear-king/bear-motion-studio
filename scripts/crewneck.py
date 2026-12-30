"""Fitted reference-style knit shirt shell; independent topology, no cloth simulation."""
import numpy as np


def neckline_shell(rest,faces,material_ids):
    # Clip the actual torso/neck surface at a slightly inclined crew neckline.
    # Use edge interpolation so neckline boundary is not a row of whole triangle cuts.
    centroid=rest[faces].mean(1)
    selected=(material_ids==10)|((material_ids==0)&(centroid[:,2]>1.30)&(centroid[:,2]<1.54))
    level=rest[:,2]-(1.455+.18*rest[:,1])
    vertices=[];tris=[];keys={}
    def add(a,b=None):
        if b is None:key=(a,a);coeff=0.
        else:
            a,b=sorted((a,b));key=(a,b);coeff=float(level[a]/(level[a]-level[b]))
        if key not in keys:keys[key]=len(vertices);vertices.append((a,key[1],coeff))
        return keys[key]
    for tri in faces[selected]:
        poly=[]
        for a,b in zip(tri,np.roll(tri,-1)):
            a,b=int(a),int(b)
            if level[a]<=0:poly.append(add(a))
            if (level[a]<=0)!=(level[b]<=0):poly.append(add(a,b))
        for j in range(1,len(poly)-1):
            if len({poly[0],poly[j],poly[j+1]})==3:tris.append((poly[0],poly[j],poly[j+1]))
    a=np.array(vertices);return a[:,:2].astype(np.int32),a[:,2].astype(np.float32),np.asarray(tris,np.int32)


def shell_pose(points,edge,t,faces,offset=.003):
    v=points[edge[:,0]]*(1-t[:,None])+points[edge[:,1]]*t[:,None]
    tri=v[faces];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal=np.zeros_like(v)
    for k in range(3):np.add.at(normal,faces[:,k],n)
    # Clipping can produce extremely small triangles. The cross product
    # has area units; a large epsilon silently collapses offset at the rim.
    magnitude=np.linalg.norm(normal,axis=1)
    if np.any(magnitude<1e-15):raise ValueError("degenerate garment normal")
    normal/=magnitude[:,None]
    return (v+offset*normal).astype(np.float32)


def neck_trim_indices(rest,edge,t):
    """Sort actual plane-intersection vertices around the neck in rest shape."""
    ids=np.flatnonzero((edge[:,0]!=edge[:,1])&(t>1e-5)&(t<1-1e-5))
    if len(ids)<12:raise ValueError('incomplete collar cut')
    v=rest[ids];center=v[:,:2].mean(0)
    theta=np.arctan2(v[:,1]-center[1],v[:,0]-center[0]);return ids[np.argsort(theta)]


def neck_trim_pose(shell,ids):
    p=shell[ids]
    # Nearly circular loop with adjacent averaging, not independent world-space ring.
    p=(np.roll(p,1,axis=0)+2*p+np.roll(p,-1,axis=0))/4
    center=p[:,:2].mean(0);rad=p[:,:2]-center
    rad/=np.maximum(np.linalg.norm(rad,axis=1)[:,None],1e-8)
    offs=np.c_[rad,.18*rad[:,1]]
    lift=np.array([0.,0.,.0005]);return np.concatenate((p-.0015*offs+lift,p+.0045*offs+lift),axis=0).astype(np.float32)


def fitted_band_fields(points):
    """Continuous collar band on the same garment surface (metres).

    Returns the distance below the cutting plane and a periodic rib coordinate.
    No floating trim geometry and no independently sorted loop.
    """
    depth=1.455+.18*points[:,1]-points[:,2]
    # Periodic azimuth gives the same value on either side of the seam.
    angle=np.arctan2(points[:,1]+.016,points[:,0])
    ribs=.5+.5*np.cos(192*angle)
    return depth.astype(np.float32),ribs.astype(np.float32)
