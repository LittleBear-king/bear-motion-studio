"""Construct real eyebrow curves from a source-view artist guide and fitted mesh.
The guide is in reference image coordinates; roots are barycentric on skin.
"""
import json
import numpy as np


def sample_guide(poly,count,rng,width):
    p=np.asarray(poly,dtype=float);delta=np.diff(p,axis=0);length=np.linalg.norm(delta,axis=1)
    if len(p)<2 or np.any(length<=0):raise ValueError('Invalid eyebrow guide')
    arc=np.r_[0,np.cumsum(length)];u=(np.arange(count)+rng.random(count))/count
    distance=u*arc[-1];seg=np.minimum(np.searchsorted(arc,distance,side='right')-1,len(delta)-1)
    a=(distance-arc[seg])/length[seg];root=p[seg]+delta[seg]*a[:,None]
    tangent=delta[seg]/length[seg,None]
    cross=np.c_[-tangent[:,1],tangent[:,0]]
    spread=width*(.70+.30*np.sin(np.pi*u))*(1-.65*u*u)
    root+=cross*(rng.uniform(-1,1,count)*spread)[:,None]
    # Inner hairs grow diagonally upward; outer hairs follow the arch.
    tangent[:,1]-=.55*np.exp(-u/.25)
    return root,tangent,u


def project_roots(points,triangles,depth):
    """Find source-image containing triangles, return indices and barycentric weights."""
    a=triangles[:,0];e1=triangles[:,1]-a;e2=triangles[:,2]-a;det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
    safe=np.where(abs(det)>1e-8,det,1.)
    out=[];bary=[];valid=[]
    for i,p in enumerate(points):
        q=p-a;u=(q[:,0]*e2[:,1]-q[:,1]*e2[:,0])/safe;v=(e1[:,0]*q[:,1]-e1[:,1]*q[:,0])/safe
        ok=(abs(det)>1e-8)&(u>=-1e-5)&(v>=-1e-5)&(u+v<=1.00001)
        ids=np.flatnonzero(ok)
        if not len(ids):continue
        j=ids[np.argmin(depth[ids])];out.append(j);bary.append((1-u[j]-v[j],u[j],v[j]));valid.append(i)
    return np.asarray(out,dtype=int),np.asarray(bary,dtype=np.float32),np.asarray(valid,dtype=int)


def build_brows(rest,faces,materials,fit_path,map_path,matte_path,rng,count=800):
    fit=np.load(fit_path,allow_pickle=False);mapping=np.load(map_path,allow_pickle=False)['head_to_body']
    art=json.loads(matte_path.read_text())['views'][str(fit['image_sha256'])];guides=art.get('brow_guides')
    if not guides:raise ValueError('Artist brow guides missing for reference')
    proj=np.full((len(rest),2),np.nan);proj[mapping]=fit['projection']
    center=rest[faces].mean(1);ok=(materials==0)&(center[:,1]<-.085)&(center[:,2]>1.595)&(center[:,2]<1.645)&(np.abs(center[:,0])<.075)&np.isfinite(proj[faces]).all((1,2))
    sel=faces[ok];tri2=proj[sel];tri3=rest[sel]
    allids=[];allw=[];alloff=[];allrad=[];allroot=[]
    for guide in guides:
        sample,tangent,u=sample_guide(guide['points'],count//len(guides),rng,guide['half_width'])
        j,w,k=project_roots(sample,tri2,tri3.mean(1)[:,1]);tangent=tangent[k];u=u[k]
        if len(j)<count//len(guides)*.75:raise ValueError(f'Insufficient brow coverage: {len(j)}')
        f=sel[j];q=tri2[j];v=tri3[j];d1=q[:,1]-q[:,0];d2=q[:,2]-q[:,0];det=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]
        s1=(tangent[:,0]*d2[:,1]-tangent[:,1]*d2[:,0])/det;s2=(d1[:,0]*tangent[:,1]-d1[:,1]*tangent[:,0])/det
        e1=v[:,1]-v[:,0];e2=v[:,2]-v[:,0];direction=e1*s1[:,None]+e2*s2[:,None];direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-8)
        normal=np.cross(e1,e2);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-8);normal*=np.where(normal[:,1]<0,1,-1)[:,None]
        root=(v*w[:,:,None]).sum(1);length=rng.uniform(.0020,.0043,len(j))*(.65+.35*np.sin(np.pi*u)**.5)
        tt=np.linspace(0,1,9)[None,:,None]
        offset=direction[:,None,:]*length[:,None,None]*tt+normal[:,None,:]*(.00008+.00048*np.sin(tt*np.pi*.75))
        radii=rng.uniform(.000016,.000025,len(j))[:,None]*(1-.84*tt[:,:,0])
        allids.append(f);allw.append(w);alloff.append(offset);allrad.append(radii);allroot.append(root)
    return tuple(np.concatenate(a,axis=0).astype(dtype) for a,dtype in ((allids,np.int32),(allw,np.float32),(alloff,np.float32),(allrad,np.float32),(allroot,np.float32)))
