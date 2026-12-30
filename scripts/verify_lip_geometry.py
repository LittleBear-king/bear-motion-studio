"""Compare central lip-edge centroid separation on aligned frames.

This is a geometric witness for the selected GNM identity, not collision,
physical closure, a human face measurement or acoustic alignment truth.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from prepare_character import checked, BODY_HASH

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--cues",type=Path,required=True)
    p.add_argument("--body",type=Path,default=Path("assets/models/gnm_body.npz"))
    a=p.parse_args()
    model=checked(a.body,BODY_HASH)
    c=np.load(a.cache,allow_pickle=False);info=json.loads(a.cues.read_text())
    r=model.template_vertex_positions
    def central(name,upper):
        ids=model.vertex_group_indices(name);ids=ids[abs(r[ids,0])<.004]
        ascending=np.argsort(r[ids,1])
        return ids[ascending[:3] if upper else ascending[-3:]]
    u,l=central("upper_lip",True),central("lower_lip",False)
    verts=c["verts"];times=c["times"]
    if verts.shape[1]!=len(r) or not np.array_equal(c["faces"],model.triangles):
        raise ValueError("Geometry/cache mismatch")
    gap=np.linalg.norm(verts[:,u].mean(1)-verts[:,l].mean(1),axis=-1)*1000
    for lo,hi,phone in info["phone_intervals"]:
        if not phone or phone[0] not in "bmpa":continue
        candidates=np.flatnonzero((times>=lo)&(times<hi))
        if not len(candidates):
            print(phone,lo,hi,"no sample at this frame rate");continue
        i=candidates[np.argmin(abs(times[candidates]-(lo+hi)/2))]
        print(f"{phone:8s} frame {i:03d}  t={times[i]:.4f}s  gap_proxy={gap[i]:.3f} mm")
if __name__=="__main__":main()
