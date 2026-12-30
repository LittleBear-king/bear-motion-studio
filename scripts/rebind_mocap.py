"""Reuse verified GNM motion on a new photo-fitted neutral character.

The motion and shape remain separate, and the new native skinning uses the
same joint rotations/root path. This does not assert real ground contact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from prepare_character import checked,BODY_HASH


def main():
    p=argparse.ArgumentParser();p.add_argument('--body',type=Path,default=Path('assets/models/gnm_body.npz'));p.add_argument('--character',type=Path,required=True);p.add_argument('--identity',type=Path,required=True);p.add_argument('--motion',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);a=p.parse_args()
    body=checked(a.body,BODY_HASH);char=np.load(a.character,allow_pickle=False);fit=np.load(a.identity,allow_pickle=False);mot=np.load(a.motion,allow_pickle=False)
    if str(fit['model_sha256'])!=BODY_HASH or not np.array_equal(char['identity'],fit['identity']):raise ValueError('Identity mismatch')
    if not np.array_equal(char['faces'],body.triangles) or not np.array_equal(mot['faces'],body.triangles):raise ValueError('Topology mismatch')
    rest=np.asarray(body(identity=fit['identity']))+fit['bind_residual'];np.testing.assert_allclose(rest,char['rest'],atol=2e-7,rtol=0)
    joints=body.joint_positions_bind_pose(fit['identity'])+fit['joint_residual'];rotation=mot['rotation'];translation=mot['translation'];n=len(rotation)
    if rotation.shape!=(n,body.num_joints,3) or translation.shape!=(n,3):raise ValueError('Bad motion shape')
    verts=np.asarray(body.vertex_positions_world(np.broadcast_to(rest,(n,)+rest.shape),np.broadcast_to(joints,(n,)+joints.shape),rotation,translation),np.float32)
    if not np.isfinite(verts).all():raise ValueError('Invalid skinned motion')
    foot=rest[:,1]<.13;error=np.linalg.norm(verts[:,foot]-mot['verts'][:,foot],axis=-1)
    output={k:char[k] for k in char.files if k not in ('verts','rotation','weights','times','fps','translation')}
    output.update(verts=verts,rotation=rotation,translation=translation,times=mot['times'],fps=mot['fps'],weights=np.zeros((n,char['weights'].shape[1]),np.float32))
    a.dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.dest,**output)
    report={'frames':n,'fps':int(mot['fps']),'motion_sha256':hashlib.sha256(a.motion.read_bytes()).hexdigest(),'character_sha256':hashlib.sha256(a.character.read_bytes()).hexdigest(),'root_displacement_m':float(np.linalg.norm(translation[-1,[0,2]]-translation[0,[0,2]])),'foot_vertex_delta_max_mm':float(error.max()*1000),'foot_vertex_delta_median_mm':float(np.median(error)*1000),'scope':'Identical retargeted rotation and root path; new photo expression-neutral surface and native skinning, no measured contact or cloth physics'}
    print(report);a.dest.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
