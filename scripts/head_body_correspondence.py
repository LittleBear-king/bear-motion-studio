"""Prove GNM v4 Head-to-Body head vertex correspondence, then fit face delta.

Same vertex count alone does not establish the mapping. Refine topology
labels on both meshes, resolve symmetric pairs by neutral geometry, require
an exact bijection and every triangle to match before using the mapping.
"""
import argparse
from collections import Counter, defaultdict
import json
import heapq
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from gnm.shape import gnm_utils
from prepare_character import checked, BODY_HASH, HEAD_HASH

def adjacency(f,n):
    a=[set() for _ in range(n)]
    for x,y,z in f:
        a[x].update((int(y),int(z)));a[y].update((int(x),int(z)));a[z].update((int(x),int(y)))
    return a

def correspondence(body,head):
    ids=body.vertex_group_indices("head")
    n=len(head.template_vertex_positions)
    if len(ids)!=n:raise ValueError("Head vertex counts differ")
    index=np.full(len(body.template_vertex_positions),-1);index[ids]=np.arange(n)
    t=index[body.triangles];t=t[np.all(t>=0,axis=1)];f=head.triangles
    if len(t)!=len(f):raise ValueError("Head triangle counts differ")
    aa,bb=adjacency(f,n),adjacency(t,n)
    a,b=[len(x) for x in aa],[len(x) for x in bb]
    for _ in range(15):
        if Counter(a)!=Counter(b):raise ValueError("Head topology label counts differ")
        table={}
        a,b=[[table.setdefault((labels[k],tuple(sorted(labels[q] for q in nei))),len(table))
              for k,nei in enumerate(adj)] for labels,adj in ((a,aa),(b,bb))]
    src,dst=defaultdict(list),defaultdict(list)
    for i,x in enumerate(a):src[x].append(i)
    for i,x in enumerate(b):dst[x].append(i)
    if Counter(a)!=Counter(b) or max(map(len,src.values()))>2:raise ValueError("Unexpected ambiguous topology classes")
    m=np.full(n,-1)
    hv=head.template_vertex_positions.copy();bv=body.template_vertex_positions[ids]
    hv+=bv.mean(0)-hv.mean(0)
    for k,s in src.items():
        d=dst[k];cost=np.linalg.norm(hv[s][:,None]-bv[d][None,:],axis=-1)
        i,j=linear_sum_assignment(cost);m[np.array(s)[i]]=np.array(d)[j]
    if len(np.unique(m))!=n or m.min()!=0 or m.max()!=n-1:raise ValueError("Not bijective")
    if set(map(tuple,np.sort(m[f],axis=1)))!=set(map(tuple,np.sort(t,axis=1))):
        raise ValueError("Triangle isomorphism proof failed")
    return ids[m]

def fit_identity(body,head,mapping,photo_identity,photo_expression=None):
    # Exact correspondences transfer the photo-fit Head's neutral displacement
    # rather than copying unrelated Head and Body face PCA coefficients by name.
    delta=head(identity=photo_identity)-head.template_vertex_positions
    face_indices=gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY,body)["face"]
    eyes_teeth=set(head.identity_names)&set(body.identity_names)
    identity=np.zeros(body.identity_dim,np.float32)
    for k,n in enumerate(body.identity_names):
        if n in eyes_teeth:identity[k]=np.clip(photo_identity[head.identity_names.index(n)],-3,3)
    base=np.asarray(body(identity=identity))
    base_delta=base[mapping]-body.template_vertex_positions[mapping]
    probes=np.broadcast_to(identity,(len(face_indices),len(identity))).copy()
    probes[np.arange(len(face_indices)),face_indices]+=1
    basis=(body(identity=probes)[:,mapping,:]-base[mapping]).transpose(1,2,0)
    # Fit skin only; leave eye and teeth common parameters under their own model.
    skin=np.intersect1d(head.vertex_group_indices("head") if "head" in head.vertex_group_names else np.arange(len(delta)),head.vertex_group_indices("skin"))
    rng=np.random.default_rng(39);rng.shuffle(skin);train,hold=skin[::2],skin[1::2]
    target=delta-base_delta
    A=basis[train].reshape(-1,len(face_indices));y=target[train].ravel()
    reg=.00022*np.sqrt(len(train))
    x=np.linalg.lstsq(np.vstack([A,reg*np.eye(len(face_indices))]),np.r_[y,np.zeros(len(face_indices))],rcond=None)[0]
    identity[face_indices]=np.clip(x,-3,3)
    after=body(identity=identity)[mapping]-body.template_vertex_positions[mapping]
    before=np.linalg.norm(delta[hold]-base_delta[hold],axis=1)
    post=np.linalg.norm(delta[hold]-after[hold],axis=1)
    # Body face PCA and Head PCA are different bases. Preserve the body
    # identity estimate when its RMS improves, then transfer the remaining
    # neutral shape exactly in bind space. The residual is skinned by GNM.
    if np.sqrt(np.mean(post**2))>=np.sqrt(np.mean(before**2)):
        identity[face_indices]=0.
    base=body(identity=identity)
    source_neutral=head(identity=photo_identity)
    if photo_expression is not None:
        if photo_expression.shape!=(head.expression_dim,) or not np.isfinite(photo_expression).all():raise ValueError("Invalid fitted expression baseline")
        fitted=head(identity=photo_identity,expression=photo_expression)
        expression_delta=fitted-source_neutral
        if np.max(np.linalg.norm(expression_delta,axis=1))>.015:raise ValueError("Fitted reference expression is not a small neutral-like displacement")
        source_neutral=fitted
    # Similarity of the two *template* anatomies, not a free world offset.
    src=head.template_vertex_positions[skin];dst=body.template_vertex_positions[mapping[skin]]
    a0=src.mean(0);b0=dst.mean(0);ac=src-a0;bc=dst-b0
    U,_,Vt=np.linalg.svd(ac.T@bc);R=U@Vt
    if np.linalg.det(R)<0:U[:,-1]*=-1;R=U@Vt
    scale=float(np.sum((ac@R)*bc)/np.sum(ac*ac))
    target=(source_neutral-a0)@R*scale+b0
    y=body.template_vertex_positions[mapping,1]
    w=np.clip((y-1.405)/.065,0,1);w=w*w*(3-2*w)
    # A vertex in the head subset may also meet body-only triangles.
    # Zero displacement exactly on that seam and feather by surface distance.
    v0=body.template_vertex_positions;is_head=np.zeros(len(v0),bool);is_head[mapping]=True
    edges=adjacency(body.triangles,len(v0));seam=[int(i) for i in mapping if any(not is_head[j] for j in edges[i])]
    distance=np.full(len(v0),np.inf);queue=[]
    for i in seam:distance[i]=0.;heapq.heappush(queue,(0.,i))
    while queue:
        d,i=heapq.heappop(queue)
        if d>distance[i] or d>.05:continue
        for j in edges[i]:
            if not is_head[j]:continue
            nd=d+float(np.linalg.norm(v0[i]-v0[j]))
            if nd<distance[j]:distance[j]=nd;heapq.heappush(queue,(nd,j))
    g=np.clip(distance[mapping]/.038,0,1)
    w*=g*g*(3-2*g)
    residual=np.zeros_like(base,dtype=np.float32)
    residual[mapping]=(target-base[mapping])*w[:,None]
    if float(np.max(np.linalg.norm(residual,axis=1)))>.065:
        raise ValueError("Unexpectedly large head/body residual")
    # Eye joints must follow their corresponding fitted Head neutral centers.
    joint_residual=np.zeros_like(body.template_joint_positions,dtype=np.float32)
    hj=head.joint_positions_bind_pose(photo_identity);bj=body.joint_positions_bind_pose(identity)
    for name in ("left_eye","right_eye"):
        i=body.joint_names.index(name);j=head.joint_names.index(name)
        shift=(hj[j]-a0)@R*scale+b0-bj[i]
        if np.linalg.norm(shift)>.018:raise ValueError(f"Unexpected eye anchor shift {name}")
        joint_residual[i]=shift
    neutral=base+residual
    fit_before=np.linalg.norm(target[hold]-base[mapping[hold]],axis=1)
    fit_after=np.linalg.norm(target[hold]-neutral[mapping[hold]],axis=1)
    if np.median(fit_after)>=np.median(fit_before):raise ValueError("Bind-space residual failed")
    # Check topology does not degenerate from the transfer.
    tris=neutral[body.triangles]
    area=np.linalg.norm(np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1)
    report={"withheld_skin_vertices":len(hold),"median_mm_before_bind_residual":float(np.median(fit_before)*1000),
            "median_mm_after_bind_residual":float(np.median(fit_after)*1000),
            "p95_mm_after_bind_residual":float(np.quantile(fit_after,.95)*1000),
            "max_bind_residual_mm":float(np.linalg.norm(residual,axis=1).max()*1000),
            "max_eye_anchor_shift_mm":float(np.linalg.norm(joint_residual,axis=1).max()*1000),
            "nonzero_triangular_area_fraction":float(np.mean(area>1e-12)),
            "seam_vertices":len(seam),"seam_residual_max_mm":float(np.linalg.norm(residual[seam],axis=1).max()*1000) if seam else 0.,"scope":"Exact head correspondence, geodesic neck fade, neutral surface transfer only; no certified collision or physical scan"}
    if photo_expression is not None:
        report["fitted_expression_baseline_max_mm"]=float(np.max(np.linalg.norm(expression_delta,axis=1))*1000)
        report["scope"]="Exact head correspondence with fitted reference expression reposed as neutral baseline; independent animated expression deltas, no scan accuracy claim"
    return identity,residual,joint_residual,report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--body",type=Path,default=Path("assets/models/gnm_body.npz"))
    p.add_argument("--head",type=Path,default=Path.home()/".cache/gnm/models/v4_0/gnm_head.npz")
    p.add_argument("--photo-fit",type=Path)
    p.add_argument("--photo-expression-baseline",action="store_true")
    p.add_argument("--dest",type=Path,default=Path("assets/reference/head-body-map.npz"))
    a=p.parse_args()
    body,head=checked(a.body,BODY_HASH),checked(a.head,HEAD_HASH)
    mapping=correspondence(body,head)
    out={"head_to_body":mapping,"model_sha256":np.array(BODY_HASH),"head_sha256":np.array(HEAD_HASH)}
    report={"mapped_vertices":len(mapping),"exact_triangle_sets":len(head.triangles)}
    if a.photo_fit:
        photo=np.load(a.photo_fit,allow_pickle=False);identity,residual,joint_residual,extra=fit_identity(body,head,mapping,photo["identity"],photo["expression"] if a.photo_expression_baseline else None)
        out.update(identity=identity,bind_residual=residual,joint_residual=joint_residual);report.update(extra)
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.dest,**out);a.dest.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
if __name__=="__main__":main()
