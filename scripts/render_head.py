"""GNM v4 fictional neutral template, deterministic turntable, no input portraits."""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import subprocess

import mitsuba as mi
import numpy as np
from PIL import Image
from gnm.shape import gnm_numpy, semantic_sampler
from gnm.shape.visualization import gnm_mitsuba, render_common, vertex_colors

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA = "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path.home()/".cache/gnm/models/v4_0/gnm_head.npz")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--expression",choices=("neutral","happy"),default="happy")
    ap.add_argument("--spp", type=int, default=8)
    ap.add_argument("--backend", choices=("cuda_ad_rgb", "llvm_ad_rgb"), default="cuda_ad_rgb")
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--dest", type=Path, default=ROOT/"public/head.mp4")
    args = ap.parse_args()
    if not (64 <= args.size <= 2048 and args.size%2 == 0 and 1 <= args.frames <= 1800 and 1 <= args.fps <= 60 and 1 <= args.spp <= 128):
        raise ValueError("Unsupported render dimensions")
    if hashlib.file_digest(args.model.open("rb"),"sha256").hexdigest() != EXPECTED_SHA:
        raise ValueError("Expected official GNM v4 Head weights")
    mi.set_variant(args.backend)  # fail closed if requested GPU is unavailable
    model = gnm_numpy.GNM.from_custom_file(str(args.model))
    v = np.asarray(model.template_vertex_positions, dtype=np.float32)
    triangles = np.asarray(model.triangles, dtype=np.int32)
    expression = None
    if args.expression == "happy":
        expression = semantic_sampler.ExpressionSampler().sample_expression(semantic_sampler.Expression.HAPPY,rng=np.random.default_rng(2026))[0]
    assert v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all()
    assert triangles.min() >= 0 and triangles.max() < len(v)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    mesh = args.dest.with_suffix(".obj")
    with mesh.open("w") as f:
        f.write("# Official GNM v4 neutral fictional template; geometry only\n")
        np.savetxt(f,v,fmt="v %.8f %.8f %.8f")
        np.savetxt(f,triangles+1,fmt="f %d %d %d")
    size = (args.size,args.size)
    _, w2c, c2i = render_common.resolve_gnm_camera_and_vertices(model,v,image_size=size)
    colors = vertex_colors.get_vertex_colors(model, color=(0.72,0.49,0.39))
    center = (v.min(axis=0)+v.max(axis=0))/2
    cmd = [args.ffmpeg,"-nostdin","-y","-loglevel","error","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{args.size}x{args.size}","-framerate",str(args.fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","18",str(args.dest)]
    process = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        with contextlib.closing(gnm_mitsuba.GNMMeshRenderer.from_gnm(model,texture=None,vertex_colors=colors,ambient_light=.18,spp=args.spp)) as renderer:
            for i in range(args.frames):
                angle = math.radians(34)*math.sin(2*math.pi*i/max(args.frames,1))
                c,s = math.cos(angle),math.sin(angle)
                rotation=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float32)
                base=v if expression is None else np.asarray(model(expression=expression * math.sin(math.pi*i/max(args.frames-1,1))**2),np.float32)
                pose=(base-center)@rotation.T+center
                result=renderer.render(pose,w2c,c2i,image_size=size)
                if float(result.alpha.max()) < .5:
                    raise RuntimeError("No visible head")
                frame=result.composite(background=(.045,.065,.09),dtype=np.uint8)
                if frame.shape != (args.size,args.size,3):
                    raise RuntimeError(f"Unexpected frame shape: {frame.shape}")
                if i == 0: Image.fromarray(frame).save(args.dest.with_suffix(".png"))
                process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait(): raise RuntimeError("FFmpeg failed")
    except BaseException:
        process.kill()
        process.wait()
        raise
    report=dict(model_sha256=EXPECTED_SHA,backend=mi.variant(),vertices=len(v),triangles=len(triangles),size=args.size,frames=args.frames,fps=args.fps,spp=args.spp,expression=args.expression,seed=2026,scope="synthetic geometry, generated expression and vertex colours; no photoreal texture, identity fitting or real-person data")
    args.dest.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__ == "__main__":
    main()
