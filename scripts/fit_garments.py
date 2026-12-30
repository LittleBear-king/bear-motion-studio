"""Adapt licensed MakeHuman clothes to GNM rest proportions and animation.
Independent garment geometry/UV preserved. This is a skinning adapter,
not a cloth dynamics or penetration guarantee.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from prepare_character import checked, BODY_HASH
from retarget_bvh import align

def blender(v):return np.stack([v[...,0],-v[...,2],v[...,1]],axis=-1)

MAP={"hips":("hips","spine_1"),"spine":("spine_1","spine_2"),"spine2":("spine_2","spine_3"),
     "chest":("spine_3","neck"),"neck":("neck","head"),"head":("head",None)}
for side,short in (("left","L"),("right","R")):
 for src,b,c in (("shoulder","shoulder","arm"),("upper_arm","arm","elbow"),("forearm","elbow","hand"),
                 ("hand","hand","hand_index_1"),("thigh","leg","knee"),("shin","knee","foot"),
                 ("foot","foot","toe_base"),("toe","toe_base",None)):
    MAP[f"{src}.{short}"]=(f"{side}_{b}",f"{side}_{c}" if c else None)

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--source",type=Path,default=Path("assets/skin-source/body.npz"))
 p.add_argument("--body",type=Path,default=Path("assets/models/gnm_body.npz"))
 p.add_argument("--cache",type=Path,required=True)
 p.add_argument("--identity",type=Path)
 p.add_argument("--dest",type=Path,default=Path("assets/garment-cache.npz"))
 a=p.parse_args()
 source_hash=hashlib.sha256(a.source.read_bytes()).hexdigest()
 if source_hash!="1532b7045fb2e4cf24e48248ee395f487d245a7658bdfe56d7838dfd72851b5d":raise ValueError("Unexpected garment source")
 c=np.load(a.cache,allow_pickle=False);s=np.load(a.source,allow_pickle=False)
 m=checked(a.body,BODY_HASH)
 identity=c["identity"] if "identity" in c else np.zeros(m.identity_dim,np.float32)
 joints=m.joint_positions_bind_pose(identity)
 if a.identity:
    d=np.load(a.identity,allow_pickle=False)
    if not np.allclose(d["identity"],identity):raise ValueError("Identity mismatch")
    if "joint_residual" in d:joints=joints+d["joint_residual"]
 tb=blender(joints);names={x:i for i,x in enumerate(m.joint_names)}
 source_names=s["bones"].tolist();joint_map=[];matrices=[]
 for i,name in enumerate(source_names):
    j,k=MAP[name];j=names[j];joint_map.append(j)
    src_axis=s["tail"][i]-s["head"][i];u=src_axis/np.linalg.norm(src_axis)
    dst_axis=tb[names[k]]-tb[j] if k else src_axis
    ratio=np.linalg.norm(dst_axis)/np.linalg.norm(src_axis)
    if k and not .48<ratio<1.65:
        # Leaf hand/toe proportions can have a different semantic endpoint.
        ratio=np.clip(ratio,.48,1.65)
    R=align(src_axis,dst_axis)
    # Mild cross-axis ease for independent garments, not a universal fit.
    S=1.025*np.eye(3)+(ratio-1.025)*np.outer(u,u)
    matrices.append(R@S)
 J=np.array(joint_map);M=np.stack(matrices)
 rotations=c["rotation"];n=len(rotations)
 translation=c["translation"] if "translation" in c else np.zeros((n,3),np.float32)
 fk=np.asarray(m.joint_transforms_world(np.broadcast_to(joints,(n,len(joints),3)),rotations,translation))
 # Blender coordinate conversion for the world-space rotations.
 C=np.array([[1,0,0],[0,0,-1],[0,1,0]])
 Rpose=C@fk[...,:3,:3]@C.T;Ppose=blender(fk[...,:3,3])
 out={"character_cache_sha256":np.array(hashlib.sha256(a.cache.read_bytes()).hexdigest()),"fps":c["fps"]}
 for name in ("shirt","shoes"):
    v=s[name+"_v"][1];gi=s[name+"_groups"];w=s[name+"_weights"].astype(float)
    if (w.sum(1)<=0).any():raise ValueError("Garment unweighted vertex")
    w/=w.sum(1,keepdims=True)
    ids=J[gi]
    adjusted=np.einsum("vkij,vkj->vki",M[gi],v[:,None,:]-s["head"][gi])+tb[ids]
    rest=(adjusted*w[:,:,None]).sum(1)
    local=rest[:,None,:]-tb[ids]
    vertices=[]
    for i in range(n):
        posed=np.einsum("vkij,vkj->vki",Rpose[i,ids],local)+Ppose[i,ids]
        vertices.append((posed*w[:,:,None]).sum(1))
    verts=np.asarray(vertices,np.float32)
    if not np.isfinite(verts).all():raise ValueError("Bad garment mesh")
    out.update({name+"_rest":rest.astype(np.float32),name+"_verts":verts,name+"_faces":s[name+"_faces"],name+"_uv":s[name+"_uv"]})
    print(name,len(rest),len(s[name+"_faces"]),n,"frames",rest.min(0),rest.max(0))
 a.dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.dest,**out)
if __name__=="__main__":main()
