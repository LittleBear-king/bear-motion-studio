"""Optional anatomy-preserving refinement of a photo-derived neutral mesh.

Keep the exact matched facial target where observed, but preserve the native
Body ear shape by fitting a rigid transform rather than free deformations.
The lower neck retains more of the original anatomy, with smooth transitions.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from prepare_character import checked, BODY_HASH


def smoothstep(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def rigid_fit(source,target):
    a,b=source.mean(0),target.mean(0)
    u,_,vt=np.linalg.svd((source-a).T@(target-b))
    if np.linalg.det(u@vt)<0:u[:,-1]*=-1
    rotation=u@vt
    return rotation,b-a@rotation


def refine(base,template,residual,ears,head):
    out=residual.copy()
    # Fade neck target as a whole except the anterior chin/mouth surface.
    y,z=template[:,1],template[:,2]
    w=np.maximum(smoothstep((y-1.475)/.072),smoothstep((z-.043)/.085))
    out[head]*=w[head,None]
    reports=[]
    for side in (1,-1):
        ids=ears[side*template[ears,0]>0]
        R,t=rigid_fit(base[ids],base[ids]+residual[ids])
        d,_=cKDTree(base[ids]).query(base[head])
        weight=1-smoothstep(d/.016)
        rigid=base[head]@R+t-base[head]
        out[head]=out[head]*(1-weight[:,None])+rigid*weight[:,None]
        reports.append({'side':side,'vertices':len(ids),'rotation_det':float(np.linalg.det(R)),
                        'median_target_change_mm':float(np.median(np.linalg.norm(out[ids]-residual[ids],axis=1))*1000)})
    return out,reports


def main():
    p=argparse.ArgumentParser();p.add_argument('--body',type=Path,default=Path('assets/models/gnm_body.npz'))
    p.add_argument('--source',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);a=p.parse_args()
    b=checked(a.body,BODY_HASH);m=np.load(a.source,allow_pickle=False);out={k:m[k] for k in m.files}
    if str(m['model_sha256'])!=BODY_HASH:raise ValueError('Body identity mismatch')
    base=np.asarray(b(identity=m['identity']));res=m['bind_residual'];head=b.vertex_group_indices('head')
    refined,report=refine(base,b.template_vertex_positions,res,b.vertex_group_indices('ears'),head)
    # Absolutely preserve the original zero-residual body seam and other untouched points.
    refined[np.linalg.norm(res,axis=1)<1e-10]=0
    neutral=base+refined;v=neutral[b.triangles];areas=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
    if not np.isfinite(neutral).all() or np.any(areas<1e-12):raise ValueError('Refined mesh degeneration')
    out['bind_residual']=refined.astype(np.float32);a.dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.dest,**out)
    print({'ears':report,'max_refinement_mm':float(np.linalg.norm(refined-res,axis=1).max()*1000),'nonzero_area_fraction':float((areas>1e-12).mean()),'scope':'Art-directed anatomy prior; not measured scanner accuracy'})
if __name__=='__main__':main()
