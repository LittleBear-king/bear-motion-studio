"""Regularized GNM face identity fit to a licensed head scan.

This is an approximate anatomical reference fit, not a certified likeness
or reconstruction. Source scan, NPZ and weights stay local. The GNM
topology and expression/pose bases remain unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gnm.shape import gnm_utils
from prepare_character import checked, BODY_HASH

def blender(v):
    return np.stack([v[...,0],-v[...,2],v[...,1]],axis=-1)

def nose(v,source):
    if source:mask=(abs(v[:,0])<.35)&(v[:,2]>.4)&(v[:,2]<2.4)
    else:mask=(abs(v[:,0])<.012)&(v[:,2]>1.54)&(v[:,2]<1.62)
    part=v[mask]
    return part[np.argmin(part[:,1])]

def register_scan(src,target):
    """Known axes for the Three.js sample: Z up, -Y anterior."""
    ns,nt=nose(src,True),nose(target,False)
    scale=(target[:,2].max()-nt[2])/(src[:,2].max()-ns[2])
    if not .03<scale<.07:raise ValueError("Unexpected head scan size/orientation")
    shift=nt-scale*ns
    return np.array(scale),shift

def fit(model,source,faces):
    bind=blender(model.template_vertex_positions)
    scale,shift=register_scan(source,bind)
    source=source*scale+shift
    # Point-to-plane normals from source triangles; normal sign does not
    # affect the least-squares cost. Exclude lower neck and shoulder points.
    tri=source[faces]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals=np.zeros_like(source)
    for i in range(3):np.add.at(normals,faces[:,i],cross)
    norm=np.linalg.norm(normals,axis=1)
    good=(norm>1e-10)&(source[:,2]>1.45)
    source=source[good];normals=normals[good]/norm[good,None]
    tree=cKDTree(source)
    regions=("forehead_region","left_temple_region","right_temple_region",
             "left_zygomatic_region","right_zygomatic_region","nose_region",
             "left_cheek_region","right_cheek_region","chin_region",
             "left_parotid_region","right_parotid_region")
    protected=("left_orbital_region","right_orbital_region","eye_sockets",
               "upper_lip_region","lower_lip_region","left_brow_region","right_brow_region")
    # Equal per-region cap prevents very dense eye/nose sampling from dominating.
    exclude=set(np.concatenate([model.vertex_group_indices(x) for x in protected]).tolist())
    selected=set()
    rng=np.random.default_rng(819)
    for reg in regions:
        ids=np.array([i for i in model.vertex_group_indices(reg) if int(i) not in exclude])
        if len(ids)>300:ids=rng.choice(ids,300,replace=False)
        selected.update(ids.tolist())
    ids=np.array(sorted(selected));rng.shuffle(ids)
    if len(ids)<500:raise RuntimeError("Insufficient fit data")
    train,hold=ids[::2],ids[1::2]
    indices=gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY,model)["face"][:40]
    base=np.zeros((len(indices),model.identity_dim),np.float32)
    base[np.arange(len(indices)),indices]=1
    # The model is linear in these identity coefficients at a fixed neutral pose.
    basis=(blender(np.asarray(model(identity=base),np.float32))-bind).transpose(1,2,0)
    b=bind[train];basis_train=basis[train]
    def metrics(v,subset):
        d,_=tree.query(v[subset])
        return {"median_mm":float(np.median(d)*1000),"p95_mm":float(np.quantile(d,.95)*1000)}
    before=metrics(bind,hold)
    a=np.zeros(len(indices));iterations=[]
    for _ in range(9):
        pred=b+np.einsum("vck,k->vc",basis_train,a)
        dist,j=tree.query(pred)
        n=normals[j];target=source[j]
        # Reject large mismatches (scan has a different expression and topology).
        w=np.minimum(1.,.006/np.maximum(dist,1e-6));w[dist>.026]=0.
        A=np.einsum("vc,vck->vk",n,basis_train)
        y=np.sum((target-b)*n,axis=1)
        Aw=A*np.sqrt(w[:,None]);yw=y*np.sqrt(w)
        damp=.00040*np.sqrt(len(train))
        aa=np.linalg.lstsq(np.vstack((Aw,damp*np.eye(len(a)))),np.r_[yw,np.zeros(len(a))],rcond=None)[0]
        aa=np.clip(aa,-1.6,1.6)
        if np.linalg.norm(aa)>3.6:aa*=3.6/np.linalg.norm(aa)
        a=.7*aa+.3*a
        iterations.append(float(np.median(dist)*1000))
    identity=np.zeros(model.identity_dim,np.float32);identity[indices]=a
    fitted=blender(np.asarray(model(identity=identity)))
    after=metrics(fitted,hold)
    # Holdout refers only to spatial vertices withheld from this fit, not
    # independent scans. A worsening fit is not silently accepted.
    if after["median_mm"]>=before["median_mm"]:raise RuntimeError(f"Withheld spatial residual worsened: {before} -> {after}")
    report={"source_scale_m_per_unit":float(scale),"source_translation_blender_m":shift.tolist(),
            "train_vertices":len(train),"withheld_vertices":len(hold),"face_modes":len(a),
            "coefficient_l2":float(np.linalg.norm(a)),"max_abs_coefficient":float(abs(a).max()),
            "withheld_nearest_vertex_before":before,"withheld_nearest_vertex_after":after,
            "fit_iteration_medians_mm":iterations,"scope":"Approximate licensed scan anatomical reference; one neutral mesh, no certified identity/scan precision"}
    return identity,scale,shift,report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mesh",type=Path,default=Path("assets/scan-source/mesh.npz"))
    p.add_argument("--body",type=Path,default=Path("assets/models/gnm_body.npz"))
    p.add_argument("--dest",type=Path,default=Path("assets/scan-identity.npz"))
    a=p.parse_args()
    source=np.load(a.mesh,allow_pickle=False);model=checked(a.body,BODY_HASH)
    identity,s,t,report=fit(model,source["vertices"],source["faces"])
    np.savez_compressed(a.dest,identity=identity,source_scale=s,source_shift=t,model_sha256=np.array(BODY_HASH),source_mesh_sha256=np.array(hashlib.sha256(a.mesh.read_bytes()).hexdigest()))
    a.dest.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
