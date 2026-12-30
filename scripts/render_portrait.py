"""Physically based synthetic GNM head still: no photos or fitted identity."""
import argparse
import hashlib
from pathlib import Path
import mitsuba as mi
import numpy as np
from PIL import Image
from gnm.shape import gnm_numpy
from gnm.shape.visualization import gnm_mitsuba, render_common
from render_head import EXPECTED_SHA

def rgb(value):
    return {"type":"rgb","value":value}

def plastic(color, rough):
    return {"type":"roughplastic","diffuse_reflectance":rgb(color),"alpha":rough,"int_ior":1.45}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=Path.home()/".cache/gnm/models/v4_0/gnm_head.npz")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--spp",type=int,default=64)
    p.add_argument("--denoise",action="store_true")
    p.add_argument("--yaw",type=float,default=17.0)
    p.add_argument("--dest",type=Path,default=Path("output/portrait.png"))
    args=p.parse_args()
    if hashlib.file_digest(args.model.open("rb"),"sha256").hexdigest()!=EXPECTED_SHA:
        raise ValueError("Wrong official GNM v4 model")
    mi.set_variant("cuda_ad_rgb")
    model=gnm_numpy.GNM.from_custom_file(str(args.model))
    v=np.asarray(model.template_vertex_positions,np.float32)
    faces=np.asarray(model.triangles,np.int32)
    n=gnm_numpy.compute_vertex_normals(v,faces).astype(np.float32)
    cam=render_common.get_look_at_world_to_camera(model,v,azimuthal_angle=args.yaw)
    _,_,K=render_common.resolve_gnm_camera_and_vertices(model,v,world_to_camera=cam,image_size=(args.size,args.size))
    # Use camera space as the scene frame for consistent studio lighting.
    v=v@cam[:3,:3].T+cam[:3,3]
    n=n@cam[:3,:3].T
    materials={
        "scleras":plastic([.75,.72,.68],.035),
        "irises":plastic([.10,.055,.025],.055),
        "pupils":plastic([.007,.007,.008],.025),
        "teeth":plastic([.79,.76,.69],.08),
        "gums":plastic([.36,.08,.095],.18),
        "tongue":plastic([.4,.1,.12],.14),
        "mouth_sock":{"type":"diffuse","reflectance":rgb([.025,.009,.01])},
        "skin":{"type":"principled","base_color":rgb([.42,.23,.16]),"roughness":.52,"metallic":0.0,"specular":.45,"sheen":.08},
    }
    # Region-specific materials, all synthetic. Do not double assign faces.
    enabled=np.zeros(len(faces),dtype=bool)
    enabled[model.triangle_indices_for_group("~eye_exteriors")]=True
    assigned=~enabled
    objects={}
    for group,material in materials.items():
        mask=np.zeros(len(faces),dtype=bool)
        mask[model.triangle_indices_for_group(group)]=True
        mask&=~assigned
        if not mask.any(): continue
        assigned|=mask
        props=mi.Properties()
        props["bsdf"]=mi.load_dict(material)
        objects[group]=gnm_mitsuba.create_mitsuba_mesh(v,faces[mask],vertex_normals=n,properties=props)
    # Any uncategorized surfaces retain the default skin material, rather than disappearing.
    if (~assigned).any():
        props=mi.Properties()
        props["bsdf"]=mi.load_dict(materials["skin"])
        objects["other"]=gnm_mitsuba.create_mitsuba_mesh(v,faces[~assigned],vertex_normals=n,properties=props)
    fov,ox,oy,world=gnm_mitsuba._compute_sensor_parameters(world_to_camera=np.eye(4,dtype=np.float32),camera_to_image=K,width=args.size,height=args.size)
    target=v.mean(axis=0).tolist()
    def area(origin,scale,power):
        return {"type":"rectangle","to_world":mi.ScalarTransform4f.look_at(origin=origin,target=target,up=[0,-1,0])@mi.ScalarTransform4f.scale([scale,scale,1]),"emitter":{"type":"area","radiance":rgb(power)}}
    scene=mi.load_dict({
        "type":"scene",
        "integrator":{"type":"path","max_depth":6,"hide_emitters":True},
        "sensor":{"type":"perspective","fov":fov,"fov_axis":"x","principal_point_offset_x":ox,"principal_point_offset_y":oy,"near_clip":.01,"far_clip":10,"to_world":mi.ScalarTransform4f(world),"sampler":{"type":"independent","sample_count":args.spp},"film":{"type":"hdrfilm","width":args.size,"height":args.size,"pixel_format":"rgba","rfilter":{"type":"box"}}},
        "env":{"type":"constant","radiance":rgb([.18,.18,.2])},
        "key":area([-.65,-.55,-.06],.45,[6.2,5.8,5.3]),
        "fill":area([.6,-.08,-.03],.6,[2.4,2.5,2.8]),
        "rim":area([.15,-.25,1.25],.35,[5.0,5.2,6.0]),
        **objects})
    raw=mi.render(scene,seed=2026,spp=args.spp)
    if args.denoise:
        raw=mi.OptixDenoiser(input_size=[args.size,args.size],denoise_alpha=False)(raw)
    rendered=np.asarray(raw)
    if rendered.shape!=(args.size,args.size,4) or not np.isfinite(rendered).all():
        raise RuntimeError("Unexpected output")
    # Film is linear HDR; fixed Reinhard and sRGB display transform.
    col=np.maximum(rendered[:,:,:3],0)
    col=col/(1+col)
    alpha=np.clip(rendered[:,:,3:4],0,1)
    col=col*alpha+np.array([.014,.023,.037],np.float32)*(1-alpha)
    srgb=np.where(col<=.0031308,12.92*col,1.055*np.power(col,1/2.4)-.055)
    args.dest.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray((np.clip(srgb,0,1)*255).astype(np.uint8)).save(args.dest)
    print(f"{mi.variant()} {args.size}x{args.size} {args.spp}spp regions={list(objects)} denoise={args.denoise} alpha={alpha.mean():.4f} {args.dest}")
if __name__=="__main__":
    main()
