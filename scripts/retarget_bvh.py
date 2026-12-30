"""Retarget named MotionBuilder-style CMU BVH to the GNM Body render cache.

BVH contains Y-up / +Z-forward data. Frame 0 is a calibration T pose,
not performance. Source lengths are converted by leg-length ratio;
optional two-bone artistic contact cleanup; no fingers or physics simulation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

MAP = {"hips": "Hips", "spine_1": "LowerBack", "spine_2": "Spine",
       "spine_3": "Neck", "neck": "Neck1", "head": "Head"}
# Each target parent orientation aligns its bind-pose outgoing vector to
# the source outgoing bone in BVH reference axes. Leaves inherit reference delta.
CHILD = {"spine_1": ("spine_2", "Spine"), "spine_2": ("spine_3", "Spine1"),
         "spine_3": ("neck", "Neck1"), "neck": ("head", "Head")}
for side in ("left", "right"):
    prefix = side.capitalize()
    for target, source in (("shoulder", "Shoulder"), ("arm", "Arm"),
                           ("elbow", "ForeArm"), ("hand", "Hand"),
                           ("leg", "UpLeg"), ("knee", "Leg"),
                           ("foot", "Foot"), ("toe_base", "ToeBase")):
        MAP[f"{side}_{target}"] = prefix + source
    for a, b, c in (("shoulder","arm","Arm"), ("arm","elbow","ForeArm"),
                    ("elbow","hand","Hand"), ("leg","knee","Leg"),
                    ("knee","foot","Foot"), ("foot","toe_base","ToeBase")):
        CHILD[f"{side}_{a}"] = (f"{side}_{b}", prefix+c)

def read_bvh(path):
    h, motion = path.read_text().split("MOTION", 1)
    tokens = iter(re.findall(r"[{}]|[^\s{}]+", h))
    def expect(x):
        got = next(tokens)
        if got != x: raise ValueError(f"Expected {x}, got {got}")
    expect("HIERARCHY"); expect("ROOT")
    names, parents, offsets, channels = [], [], [], []
    def parse(name, parent):
        if name in names: raise ValueError(f"Duplicate joint {name}")
        index = len(names)
        names.append(name); parents.append(parent)
        expect("{"); expect("OFFSET")
        offsets.append([float(next(tokens)) for _ in range(3)])
        expect("CHANNELS")
        channels.append([next(tokens) for _ in range(int(next(tokens)))])
        while True:
            t = next(tokens)
            if t == "}": break
            if t == "JOINT": parse(next(tokens), index)
            elif t == "End":
                expect("Site"); expect("{"); expect("OFFSET")
                for _ in range(3): float(next(tokens))
                expect("}")
            else: raise ValueError(f"Unknown token {t}")
    parse(next(tokens), -1)
    lines = motion.strip().splitlines()
    count = int(lines[0].split(":")[1]); dt=float(lines[1].split(":")[1])
    data=np.array([[float(v) for v in l.split()] for l in lines[2:] if l.strip()])
    if count < 2 or not np.isfinite(dt) or dt <= 0 or data.shape!=(count,sum(map(len,channels))) or not np.isfinite(data).all():
        raise ValueError("Invalid motion shape, duration or values")
    mats=[]; trans=np.zeros((count,3)); k=0
    for i,labels in enumerate(channels):
        if len(set(labels))!=len(labels): raise ValueError("Duplicate channel")
        rot=[]; vals=[]
        for n,c in enumerate(labels):
            if c in ("Xposition","Yposition","Zposition") and i==0:
                trans[:, "XYZ".index(c[0])]=data[:,k+n]
            elif c in ("Xrotation","Yrotation","Zrotation"):
                rot.append(c[0]);vals.append(data[:,k+n])
            else: raise ValueError(f"Unsupported channel {names[i]}:{c}")
        if len(rot)!=3 or len(set(rot))!=3: raise ValueError("Need three rotation axes")
        mats.append(Rotation.from_euler("".join(rot),np.stack(vals,axis=1),degrees=True).as_matrix())
        k+=len(labels)
    glob=[]; pos=[]
    for i,p in enumerate(parents):
        if p<0:
            glob.append(mats[i]);pos.append(trans+offsets[i])
        else:
            glob.append(glob[p]@mats[i]);pos.append(pos[p]+glob[p]@np.array(offsets[i]))
    return names,np.array(offsets),np.stack(glob,axis=1),np.stack(pos,axis=1),dt

def align(a,b):
    """Proper shortest rotation mapping direction a onto b (column vectors)."""
    a=np.array(a,dtype=float);b=np.array(b,dtype=float)
    if min(np.linalg.norm(a),np.linalg.norm(b))<1e-10:raise ValueError("Zero-length bone direction")
    a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    axis=np.cross(a,b);d=np.clip(np.dot(a,b),-1,1);n=np.linalg.norm(axis)
    if n<1e-10:
        if d>0: return np.eye(3)
        axis=np.cross(a,np.eye(3)[np.argmin(abs(a))]);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(np.pi*axis).as_matrix()
    return Rotation.from_rotvec(axis/n*np.arctan2(n,d)).as_matrix()

def retarget(names,offsets,glob,pos,dt,target_names,parents,bind,fps):
    if len(glob)<3 or fps<=0:raise ValueError("Need calibration frame, two captured frames and positive fps")
    missing=set(MAP.values())-set(names)
    if missing or not set(MAP).issubset(target_names):raise ValueError(f"Missing required joints {missing}")
    s={n:i for i,n in enumerate(names)};t={n:i for i,n in enumerate(target_names)}
    time=np.arange(len(glob)-1)*dt
    outtime=np.arange(int(np.floor(time[-1]*fps))+1)/fps
    # Frame 0 is the converter's approximate T pose, not captured motion.
    projected={}
    for n,src in MAP.items():
        q=s[src]
        if n in CHILD and not n.endswith("_shoulder"):
            dest,sc=CHILD[n]
            source_direction=offsets[s[sc]]
            corr=align(bind[t[dest]]-bind[t[n]],source_direction)
        else:
            corr=glob[0,q].T
        r=glob[1:,q]@corr
        projected[n]=Slerp(time,Rotation.from_matrix(r))(outtime).as_matrix()
    rel=[];absolute=[]
    for i,n in enumerate(target_names):
        parent=np.broadcast_to(np.eye(3),(len(outtime),3,3)) if parents[i]<0 else absolute[parents[i]]
        r=projected.get(n,parent) # uncaptured finger/eye joints keep neutral local poses
        absolute.append(r)
        rel.append(np.swapaxes(parent,-1,-2)@r)
    # Uniform scale from summed bilateral thigh/shank lengths in bind skeletons.
    gnm_len=src_len=0.
    for side in ("left","right"):
        for a,b in (("leg","knee"),("knee","foot")):
            gnm_len+=np.linalg.norm(bind[t[f"{side}_{a}"]]-bind[t[f"{side}_{b}"]])
            src_len+=np.linalg.norm(offsets[s[MAP[f"{side}_{b}"]]])
    scale=gnm_len/src_len
    root=pos[1:,s["Hips"]].copy();root[:,[0,2]]-=root[0,[0,2]];root[:,1]-=pos[0,s["Hips"],1]
    translation=scale*np.stack([np.interp(outtime,time,root[:,i]) for i in range(3)],axis=1)
    r=np.stack(rel,axis=1)
    rv=Rotation.from_matrix(r.reshape(-1,3,3)).as_rotvec().reshape(len(outtime),len(target_names),3)
    return rv,translation,outtime,scale,np.stack(absolute,axis=1)

def solve_leg(hip, knee, ankle, target):
    """Preserve knee bend plane and segment lengths while reaching a target."""
    l1=np.linalg.norm(knee-hip);l2=np.linalg.norm(ankle-knee)
    vector=target-hip;d=np.linalg.norm(vector)
    if min(l1,l2,d)<1e-8:raise ValueError("Degenerate limb")
    direction=vector/d;reach=np.clip(d,abs(l1-l2)+1e-5,l1+l2-1e-5)
    radial=knee-hip;radial-=direction*np.dot(radial,direction)
    if np.linalg.norm(radial)<1e-8:
        radial=np.cross(direction,np.eye(3)[np.argmin(abs(direction))])
    radial/=np.linalg.norm(radial)
    along=(l1*l1-l2*l2+reach*reach)/(2*reach)
    height=np.sqrt(max(l1*l1-along*along,0.))
    return hip+direction*along+radial*height,hip+direction*reach

def contact_masks(names,pos,dt,time,scale):
    """Low-speed, low-height source-ankle proxy; not captured contact labels."""
    source_t=np.arange(len(pos)-1)*dt;ret={}
    for side in ("left","right"):
        foot=pos[1:,names.index(side.capitalize()+"Foot")]*scale
        speed=np.linalg.norm(np.gradient(foot[:,[0,2]],dt,axis=0),axis=1)
        raw=(speed<.28)&(foot[:,1]<np.quantile(foot[:,1],.28)+.02)
        ret[side]=np.interp(time,source_t,raw.astype(float))>.5
    return ret

def sole_metrics(verts,rest,masks,fps):
    report={}
    for side,sign in (("left",1),("right",-1)):
        sole=(rest[:,1]<.025)&(rest[:,0]*sign>0)
        low=verts[:,sole,1].min(1)
        xy=verts[:,sole][:,:,[0,2]].mean(1)
        active=masks[side];pairs=active[:-1]&active[1:]
        speeds=np.linalg.norm(np.diff(xy,axis=0),axis=1)*fps
        report[side]={"proxy_frames":int(active.sum()),"median_sole_height_m":float(np.median(low[active])) if active.any() else None,
                      "median_sole_speed_mps":float(np.median(speeds[pairs])) if pairs.any() else None,
                      "floor_min_m":float(low.min())}
    return report

def clean_contacts(model,verts,rest,expected,fk,translation,masks,fps):
    absolute=expected.copy();targets=absolute.copy();clamped=0
    index={n:i for i,n in enumerate(model.joint_names)}
    n=len(verts);goals={};legs={};sole_data={}
    for side,sign in (("left",1),("right",-1)):
        thigh,knee,foot=[index[f"{side}_{k}"] for k in ("leg","knee","foot")]
        legs[side]=(thigh,knee,foot)
        sole=(rest[:,1]<.025)&(rest[:,0]*sign>0)
        height=verts[:,sole,1].min(1);xy=verts[:,sole][:,:,[0,2]].mean(1)
        sole_data[side]=height
        goals[side]=fk[:,foot,:3,3].copy()
        edges=np.flatnonzero(np.diff(np.r_[False,masks[side],False].astype(int)))
        for start,end in edges.reshape(-1,2):
            if end-start<3:continue
            anchor=np.median(xy[start:end],axis=0)
            for i in range(start,end):
                blend=min(1.,(i-start+1)/3.,(end-i)/3.)
                offset=np.array([anchor[0]-xy[i,0],-height[i],anchor[1]-xy[i,1]])*blend
                goals[side][i]+=offset
    # Lower the whole pelvis only as much as required for reachable stance goals.
    drop=np.zeros(n)
    for side,(thigh,knee,foot) in legs.items():
        h,k,f=np.moveaxis(np.take(fk[...,:3,3],[thigh,knee,foot],axis=1),1,0)
        reach=np.linalg.norm(k-h,axis=1)+np.linalg.norm(f-k,axis=1)-.003
        delta=h-goals[side]
        allowable=np.sqrt(np.maximum(reach**2-np.sum(delta[:,[0,2]]**2,axis=1),0))
        need=np.maximum(delta[:,1]-allowable,0)
        drop=np.maximum(drop,np.where(masks[side],need,0))
    # Symmetric 3-frame max envelope plus finish blend; no per-frame floor snapping.
    drop=np.maximum.reduce([np.r_[drop[0],drop[:-1]],drop,np.r_[drop[1:],drop[-1]]])
    drop=np.minimum(drop,.085)
    translation[:,1]-=drop
    fk[...,1,3]-=drop[:,None]
    for side,(thigh,knee,foot) in legs.items():
        for i in range(n):
            # Swing follows pelvis, only fix penetration predicted by its sole height.
            goal=goals[side][i].copy()
            if not masks[side][i]:
                goal[1]-=min(drop[i],sole_data[side][i])
            h,k,f=fk[i,[thigh,knee,foot],:3,3]
            if np.linalg.norm(goal-f)<1e-6:continue
            new_k,new_f=solve_leg(h,k,f,goal)
            if np.linalg.norm(new_f-goal)>1e-4:clamped+=1
            targets[i,thigh]=align(k-h,new_k-h)@absolute[i,thigh]
            targets[i,knee]=align(f-k,new_f-new_k)@absolute[i,knee]
    rel=[]
    for i,parent in enumerate(model.joint_parent_indices):
        rel.append(targets[:,i] if parent<0 else np.swapaxes(targets[:,parent],-1,-2)@targets[:,i])
    rotations=np.stack(rel,axis=1)
    world=Rotation.from_matrix(rotations.reshape(-1,3,3)).as_rotvec().reshape(len(verts),model.num_joints,3)
    bone=model.world_aligned_to_bone_aligned_rotations(world.astype(np.float32))
    result=np.asarray(model(rotations=bone,translation=translation.astype(np.float32)),np.float32)
    # Uniform residual correction only, to avoid applying a different floor per frame.
    shift=max(0.,-float(result[...,1].min()))
    result[...,1]+=shift;translation[:,1]+=shift
    return result,bone,shift,clamped,float(drop.max())

def main():
    from prepare_character import checked, BODY_HASH
    p=argparse.ArgumentParser()
    p.add_argument("--bvh",type=Path,required=True)
    p.add_argument("--body",type=Path,default=Path("assets/models/gnm_body.npz"))
    p.add_argument("--base-cache",type=Path,default=Path("assets/character-zh-cache.npz"))
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--contact-cleanup",action="store_true")
    p.add_argument("--dest",type=Path,default=Path("assets/mocap-cache.npz"))
    a=p.parse_args()
    if a.fps<=0:raise ValueError("fps must be positive")
    model=checked(a.body,BODY_HASH)
    names,offsets,glob,pos,dt=read_bvh(a.bvh)
    rv,translation,time,scale,expected=retarget(names,offsets,glob,pos,dt,model.joint_names,model.joint_parent_indices,model.template_joint_positions,a.fps)
    bone=model.world_aligned_to_bone_aligned_rotations(rv.astype(np.float32))
    base=np.load(a.base_cache,allow_pickle=False)
    if not np.array_equal(base["faces"],model.triangles):raise ValueError("Base material cache topology mismatch")
    # Independent FK world-block check against mapped global rotations.
    bind=np.broadcast_to(model.template_joint_positions,(len(time),model.num_joints,3))
    fk=model.joint_transforms_world(bind,bone,translation)
    error=float(np.max(np.abs(fk[...,:3,:3]-expected)))
    if error>2e-5:raise RuntimeError(f"FK convention mismatch: {error}")
    verts=np.asarray(model(rotations=bone,translation=translation.astype(np.float32)),np.float32)
    if not np.isfinite(verts).all():raise ValueError("Non-finite posed mesh")
    # A single global height shift, not per-frame foot snapping.
    shift=-float(verts[...,1].min())
    verts[...,1]+=shift;translation[:,1]+=shift
    rest=base["rest"];diagnostics={}
    masks=contact_masks(names,pos,dt,time,scale)
    pre=sole_metrics(verts,rest,masks,a.fps)
    cleanup_shift=0.;clamped=0;pelvis_drop=0.
    if a.contact_cleanup:
        fk[...,1,3]+=shift
        verts,bone,cleanup_shift,clamped,pelvis_drop=clean_contacts(model,verts,rest,expected,fk,translation,masks,a.fps)
    post=sole_metrics(verts,rest,masks,a.fps)
    for side,sign in [("left",1),("right",-1)]:
        sole=(rest[:,1]<.025)&(rest[:,0]*sign>0)
        low=verts[:,sole,1].min(1);center=verts[:,sole][:,:,[0,2]].mean(1)
        speed=np.linalg.norm(np.diff(center,axis=0),axis=1)*a.fps
        near=(low[:-1]<.02)&(low[1:]<.02)
        diagnostics[side]={"sole_vertices":int(sole.sum()),"min_height_m":float(low.min()),"max_height_m":float(low.max()),"near_floor_intervals":int(near.sum()),"proxy_median_horizontal_speed_mps":float(np.median(speed[near])) if near.any() else None}
    out={k:base[k] for k in ["rest","faces","materials","material_names","scalp","scalp_weight","collar_weight","brows","head_indices"]}
    out.update(verts=verts,rotation=bone,translation=translation,times=time,fps=np.array(a.fps))
    a.dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.dest,**out)
    report={"source_file":a.bvh.name,"sha256":hashlib.sha256(a.bvh.read_bytes()).hexdigest(),"source_frames":len(glob),"calibration_frames_excluded":1,"source_fps":1/dt,"output_frames":len(time),"output_fps":a.fps,"mapped_joints":len(MAP),"scale_m_per_source_unit":float(scale),"fk_global_rotation_max_abs_error":error,"constant_floor_shift_m":shift,"root_displacement_m":float(np.linalg.norm(translation[-1,[0,2]]-translation[0,[0,2]])),"sole_proximity_proxy":diagnostics,"source_contact_proxy_before_cleanup":pre,"source_contact_proxy_after_cleanup":post,"cleanup_enabled":a.contact_cleanup,"cleanup_uniform_floor_shift_m":cleanup_shift,"ik_reach_clamped_solves":clamped,"max_pelvis_drop_m":pelvis_drop,"limits":"Heuristic source near-ground low-speed masks, optional artistic two-bone IK, no measured contacts, mocap fingers, cloth physics, or ground reaction forces."}
    a.dest.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))

if __name__=="__main__": main()
