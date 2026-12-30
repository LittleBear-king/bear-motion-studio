"""Bake one fictional GNM Body character with synchronized speech and art-directed gestures."""
import argparse
import hashlib
import json
import math
import wave
from pathlib import Path
import numpy as np
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr.openxr_to_pca.openxr_to_pca_converter import OpenXRToPCAConverter
from visemes import frame_pose

BODY_HASH="262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353"
HEAD_HASH="89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"
OPENXR_HASH="92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229"
MATERIALS=["skin","lip","sclera","iris","pupil","cornea","teeth","gums","tongue","mouth","shirt","trousers","shoes","scalp"]

def checked(path,expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:raise ValueError(f"Wrong model file: {path.name}")
    return gnm_numpy.GNM.from_custom_file(str(path))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--body",type=Path,default=Path("assets/models/gnm_body.npz"))
    p.add_argument("--head",type=Path,default=Path.home()/".cache/gnm/models/v4_0/gnm_head.npz")
    p.add_argument("--openxr",type=Path,default=Path.home()/".cache/gnm/models/v4_0/gnm_openxr_head.npz")
    p.add_argument("--cues",type=Path,default=Path("output/speech.json"))
    p.add_argument("--audio",type=Path,help="Required when cue file binds exact WAV by SHA256")
    p.add_argument("--identity",type=Path,help="Optional local fitted GNM neutral identity")
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--gaze-yaw",type=float,default=None,help="Art-directed eye yaw in radians")
    p.add_argument("--gaze-pitch",type=float,default=0.,help="Art-directed eye pitch in radians")
    p.add_argument("--rest-lip-contact-mm",type=float,default=0.,help="Bounded bind-space resting lip contact corrective, [0,1.5] mm")
    p.add_argument("--blink-peak",type=float,default=.85,help="Peak of native normalized blink channel, [0,1]")
    p.add_argument("--acting-style",choices=("demo","natural"),default="demo")
    p.add_argument("--dest",type=Path,default=Path("assets/character-cache.npz"))
    a=p.parse_args()
    if not 0<=a.rest_lip_contact_mm<=1.5:p.error("resting lip contact must be in [0,1.5] mm")
    if not 0<=a.blink_peak<=1:p.error("blink peak must be in [0,1]")
    body=checked(a.body,BODY_HASH); head=checked(a.head,HEAD_HASH); ox=checked(a.openxr,OPENXR_HASH)
    if list(head.expression_names)!=list(body.expression_names):raise RuntimeError("Face expression basis mismatch")
    converter=OpenXRToPCAConverter(head,ox)
    identity=np.zeros(body.identity_dim,np.float32)
    bind_residual=np.zeros_like(body.template_vertex_positions,np.float32)
    joint_residual=np.zeros_like(body.template_joint_positions,np.float32)
    if a.identity:
        data=np.load(a.identity,allow_pickle=False)
        identity=np.asarray(data["identity"],np.float32)
        if str(data["model_sha256"])!=BODY_HASH or identity.shape!=(body.identity_dim,) or not np.isfinite(identity).all():
            raise ValueError("Invalid or mismatched GNM identity")
        if "bind_residual" in data:
            bind_residual=np.asarray(data["bind_residual"],np.float32)
            joint_residual=np.asarray(data["joint_residual"],np.float32)
            if bind_residual.shape!=body.template_vertex_positions.shape or joint_residual.shape!=body.template_joint_positions.shape or not np.isfinite(bind_residual).all() or not np.isfinite(joint_residual).all():
                raise ValueError("Invalid residual geometry")
    cues=json.loads(a.cues.read_text())
    if not all(math.isfinite(x) and abs(x)<=.4 for x in (a.gaze_yaw or 0.,a.gaze_pitch)):
        raise ValueError("Invalid art-directed gaze angle")
    if not math.isfinite(cues["duration"]) or cues["duration"]<=0 or a.fps<=0:
        raise ValueError("Invalid duration or fps")
    prev=-1.
    for event in cues["events"]:
        ms=event["ms"]
        if not math.isfinite(ms) or ms<prev or ms<0 or ms>1000*cues["duration"]+1 or not isinstance(event["phone"],str):
            raise ValueError("Invalid cue time or phone label")
        prev=ms
    if "audio_sha256" in cues and a.audio is None:
        raise ValueError("Hash-bound cues require --audio")
    if a.audio is not None:
        if "audio_sha256" in cues and hashlib.sha256(a.audio.read_bytes()).hexdigest()!=cues["audio_sha256"]:
            raise ValueError("Cue/WAV hash mismatch")
        with wave.open(str(a.audio),"rb") as w:
            if abs(w.getnframes()/w.getframerate()-cues["duration"])>.001:
                raise ValueError("Cue/WAV duration mismatch")
    nframes=math.ceil(cues["duration"]*a.fps)
    names={n:i for i,n in enumerate(ox.expression_names)}
    j={n:i for i,n in enumerate(body.joint_names)}
    weights=np.zeros((nframes,ox.expression_dim),np.float32)
    world=np.zeros((nframes,body.num_joints,3),np.float32)
    ts=np.arange(nframes)/a.fps
    for i,t in enumerate(ts):
        # Input timestamps belong to the exact PCM generated by speech_cues.py.
        for k,v in frame_pose(cues["events"],t).items():
            if k not in names: raise ValueError(f"Unknown expression: {k}")
            weights[i,names[k]]=v
        # An independently timed blink, not driven by audio loudness.
        blink=a.blink_peak*math.exp(-.5*((t-1.25)/.065)**2)
        weights[i,names["eyes_closed_l"]]=weights[i,names["eyes_closed_r"]]=blink
        # Authored standing performance: subtle nod and right-hand presentation gesture.
        u=t/max(cues["duration"],.01)
        g=math.sin(math.pi*u)**2
        world[i,j["right_arm"],2]=.30-.62*g
        world[i,j["left_arm"],2]=-.30+.1*g
        world[i,j["right_elbow"],0]=-.20-.62*g
        world[i,j["left_elbow"],0]=-.14
        world[i,j["right_hand"],1]=.12*g
        world[i,j["spine_2"],1]=.09*math.sin(2*math.pi*u)
        world[i,j["neck"],1]=-.06*g
        world[i,j["head"],0]=.08*math.sin(2*math.pi*u)
        world[i,j["head"],1]=.11*math.sin(math.pi*u)
        if a.acting_style=="natural":
            # Lower relaxed arms at rest, raise one forearm for explanation.
            world[i,j["right_arm"],2]=.68-.39*g
            world[i,j["left_arm"],2]=-.68+.10*g
            world[i,j["right_elbow"],0]=-.16-.53*g
            world[i,j["left_elbow"],0]=-.10
            world[i,j["right_hand"],1]=.06*g
        # Small independent binocular gaze, compensating scripted head yaw.
        if a.gaze_yaw is not None:
            for eye in ("left_eye","right_eye"):
                world[i,j[eye],1]=a.gaze_yaw-world[i,j["head"],1] + .018*math.sin(2*math.pi*t/.89)
                world[i,j[eye],0]=a.gaze_pitch-world[i,j["head"],0]*.7
    bone=body.world_aligned_to_bone_aligned_rotations(world)
    if a.acting_style=="natural":
        for side in ("left","right"):
            for finger in ("index","middle","ring","pinky"):
                for k,flexion in ((1,.12),(2,.24),(3,.18)):
                    name=f"{side}_hand_{finger}_{k}"
                    if name in j:bone[:,j[name],0]=flexion
    expr=converter(weights)
    repeated=np.broadcast_to(identity,(nframes,len(identity)))
    if np.any(bind_residual) or a.rest_lip_contact_mm:
        bind=body.vertex_positions_bind_pose(repeated,expr)+bind_residual
        if a.rest_lip_contact_mm:
            from lip_contact import resting_lip_offset,resting_gate
            rest0=np.asarray(body(identity=identity),np.float32)+bind_residual
            skin=body.vertex_group_indices("skin")
            # GNM marks the internal mouth sock as skin; do not move its
            # internal surface or teeth during a purely resting-lip fix.
            skin=np.setdiff1d(skin,body.vertex_group_indices("mouth_sock"))
            d=resting_lip_offset(rest0,body.vertex_group_indices("upper_lip"),body.vertex_group_indices("lower_lip"),skin,a.rest_lip_contact_mm)
            gate=resting_gate(weights[:,names["jaw_drop"]],weights[:,names["lip_pressor_l"]])
            bind+=gate[:,None,None]*d[None]
        joints=body.joint_positions_bind_pose(repeated)+joint_residual
        verts=np.asarray(body.vertex_positions_world(bind,joints,bone,np.zeros((nframes,3),np.float32)),np.float32)
    else:
        verts=np.asarray(body(identity=repeated,expression=expr,rotations=bone),np.float32)
    rest=np.asarray(body(identity=identity),np.float32)+bind_residual
    faces=np.asarray(body.triangles,np.int32)
    # Keep the underlying body fully clothed with fitted fabric regions; no photo-derived assets.
    centers=rest[faces].mean(axis=1)
    ids=np.full(len(faces),MATERIALS.index("shirt"),np.int16)
    ids[centers[:,1]<.91]=MATERIALS.index("trousers")
    ids[centers[:,1]<.115]=MATERIALS.index("shoes")
    def group(n):return body.triangle_indices_for_group(n)
    for region in ("head","left_hand","right_hand"):
        ids[group(region)]=MATERIALS.index("skin")
    for region,material in (("upper_lip","lip"),("lower_lip","lip"),("scleras","sclera"),("irises","iris"),("pupils","pupil"),("eye_exteriors","cornea"),("teeth","teeth"),("gums","gums"),("tongue","tongue"),("mouth_sock","mouth")):
        ids[group(region)]=MATERIALS.index(material)
    # Clothing collar covers the very lowest neck triangles below the neck/collar line.
    collar_weight=np.zeros(len(rest),np.float32)
    neck_ids=body.vertex_group_indices("head","&skin")
    collar_weight[neck_ids]=np.clip((1.46-rest[neck_ids,1])/.006,0,1)
    # Scalp groom is sampled from actual skin triangles. Declared front hairline is higher.
    headskin=np.zeros(len(faces),dtype=bool);headskin[body.triangle_indices_for_group("head","&skin")]=True
    threshold=1.545+.101*np.clip((centers[:,2]+.06)/.20,0,1)
    ears=np.zeros(len(faces),dtype=bool);ears[body.triangle_indices_for_group("ears")]=True
    scalp=headskin&~ears&(centers[:,1]>threshold)&(ids==MATERIALS.index("skin"))
    scalp_weight=np.zeros(len(rest),np.float32)
    head_ids=body.vertex_group_indices("head","&skin")
    vert_threshold=1.545+.101*np.clip((rest[:,2]+.06)/.20,0,1)
    delta=np.clip((rest[:,1]-vert_threshold)/.007,0,1)
    scalp_weight[head_ids]=delta[head_ids]**2*(3-2*delta[head_ids])
    scalp_weight[body.vertex_group_indices("ears")]=0
    brows=np.concatenate([body.triangle_indices_for_group("left_brow_region"),body.triangle_indices_for_group("right_brow_region")])
    brows=brows[(np.abs(centers[brows,1]-1.620)<.0035)&(centers[brows,2]>.108)]
    if not np.isfinite(verts).all() or verts.shape!=(nframes,len(rest),3):raise RuntimeError("Invalid animation cache")
    if nframes<2 or np.max(np.linalg.norm(verts[-1]-verts[nframes//2],axis=1))<.01:raise RuntimeError("No body movement")
    if not np.any(scalp):raise RuntimeError("Empty scalp")
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.dest,verts=verts,rest=rest,faces=faces,materials=ids,material_names=np.array(MATERIALS),scalp=np.flatnonzero(scalp),scalp_weight=scalp_weight,collar_weight=collar_weight,brows=brows,weights=weights,rotation=bone,fps=np.array(a.fps),times=ts,head_indices=body.vertex_group_indices("head"),identity=identity)
    report={"vertices":len(rest),"triangles":len(faces),"joints":body.num_joints,"frames":nframes,"fps":a.fps,"audio_seconds":cues["duration"],"scalp_triangles":int(scalp.sum()),"expression_channels":ox.expression_dim,"scope":"GNM body with optional local anatomical reference identity; authored standing gesture, art-directed viseme weights from supplied cue times; no certified identity reproduction or mocap"}
    a.dest.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
if __name__=="__main__":main()
