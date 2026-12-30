"""Export only the official GNM Body triangle-corner UDIM mapping for local use."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from gnm.shape import gnm_numpy
BODY_HASH="262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",type=Path,default=Path("assets/models/gnm_body.npz"));p.add_argument("--dest",type=Path,default=Path("assets/gnm-body-uv.npz"));a=p.parse_args()
    with a.model.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=BODY_HASH:raise ValueError("Wrong GNM Body model")
    m=gnm_numpy.GNM.from_custom_file(str(a.model));uv=m.triangle_uvs_udim
    if uv.shape!=(len(m.triangles),3,2) or not np.isfinite(uv).all():raise ValueError("Invalid UV topology")
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.dest,faces=m.triangles,uv=uv)
    print(uv.shape,"official triangle UDIM UV mapping")
