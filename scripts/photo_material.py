"""Photo-projection material for an exactly mapped GNM Head->Body topology.

Source is an original generated fictional actor reference. It includes baked
lighting; this is an assisted art projection, not recovery of measured albedo.
"""
import hashlib
import json
from hairline import polygon_matte
from pathlib import Path
import bpy
import numpy as np
from blender_character import blender_space

def raster_depth(projected,depth,faces,width,height):
    """Small CPU perspective z-buffer to reject self-occluded projected points."""
    zbuf=np.full((height,width),np.inf,np.float32)
    for tri in faces:
        q=projected[tri];z=depth[tri]
        if np.any(z<=0):continue
        lo=np.maximum(np.floor(q.min(0)).astype(int),0)
        hi=np.minimum(np.ceil(q.max(0)).astype(int),[width-1,height-1])
        if np.any(hi<lo):continue
        d=q[1:]-q[0];det=d[0,0]*d[1,1]-d[0,1]*d[1,0]
        if abs(det)<1e-8:continue
        yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        dx=xx+.5-q[0,0];dy=yy+.5-q[0,1]
        b=(dx*d[1,1]-dy*d[1,0])/det;c=(d[0,0]*dy-d[0,1]*dx)/det;a=1-b-c
        inside=(a>=-1e-4)&(b>=-1e-4)&(c>=-1e-4)
        value=1/np.maximum(a/z[0]+b/z[1]+c/z[2],1e-8)
        view=zbuf[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        np.minimum(view,np.where(inside,value,np.inf),out=view)
    return zbuf

def linear_srgb(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

def view_data(cache,fit_path,reference,h2b,mattes=None):
    fit=np.load(fit_path,allow_pickle=False)
    if hashlib.sha256(reference.read_bytes()).hexdigest()!=str(fit["image_sha256"]):
        raise ValueError("Photo reference / fit byte mismatch")
    r=blender_space(cache["rest"])
    p=fit["projection"];width,height=map(int,fit["image_size"]);v=fit["vertices"];cam=fit["camera"]
    vc=v@cam[:3,:3].T+cam[:3,3];tri=fit["faces"]
    tc=vc[tri];normals=np.cross(tc[:,1]-tc[:,0],tc[:,2]-tc[:,0])
    vn=np.zeros_like(vc)
    for k in range(3):np.add.at(vn,tri[:,k],normals)
    norm=np.linalg.norm(vn,axis=1);vn/=np.maximum(norm[:,None],1e-9)
    view=-vc/np.maximum(np.linalg.norm(vc,axis=1)[:,None],1e-9)
    cos=np.sum(vn*view,axis=1)
    zbuf=raster_depth(p,vc[:,2],tri,width,height)
    xy=np.clip(np.floor(p).astype(int),[0,0],[width-1,height-1])
    inside=(p[:,0]>=1)&(p[:,0]<width-1)&(p[:,1]>=1)&(p[:,1]<height-1)
    close_z=np.full(len(p),np.inf)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            close_z=np.minimum(close_z,zbuf[np.clip(xy[:,1]+dy,0,height-1),np.clip(xy[:,0]+dx,0,width-1)])
    vis=inside&(vc[:,2]>0)&(vc[:,2]-close_z<.006)
    strength=np.clip((cos-.12)/.42,0,1)*vis
    # Load reference pixels via a packed Blender sRGB image.
    image=bpy.data.images.load(str(reference.resolve()),check_existing=True)
    raw=np.empty(width*height*4,np.float32);image.pixels.foreach_get(raw);raw=raw.reshape(height,width,4)
    rgb=raw[height-1-xy[:,1],xy[:,0],:3]
    luma=rgb@np.array([.2126,.7152,.0722])
    # Skin mask rejects background, garments or dark hair at the neckline.
    skinlike=np.clip((rgb[:,0]-rgb[:,2]+.015)/.045,0,1)*np.clip((luma-.085)/.17,0,1)
    # Retain real-looking dark eyebrow/stubble texture over face; apply
    # a conservative skin-color gate only below the jaw/at projected rim.
    y_rest=r[h2b,2]
    skinstrength=strength*np.where(y_rest>1.488,1.,skinlike)
    # Keep eyes independent, and avoid projection of the rear head / scalp.
    photo_uv=np.full((len(r),2),.5,np.float32)
    photo_uv[h2b]=(p+np.array([.5,.5]))/np.array([width,height])
    photo_uv[h2b,1]=1-photo_uv[h2b,1]
    confidence=np.zeros(len(r),np.float32);confidence[h2b]=skinstrength
    confidence[h2b]*=np.clip((r[h2b,2]-1.432)/.046,0,1)
    # Use same camera fit geometry for explicit hairline guidance only;
    # the hair is rendered as native fibers, not painted hair.
    hair_pixel=(luma<.19)&vis&((p[:,1]<235)|((y_rest>1.632)&(skinlike<.7)))
    skinstrength=np.where(hair_pixel,0.,skinstrength)
    # Suppress lateral non-skin at the jaw and gently taper projected
    # skin color near the native scalp transition. Hair guides stay separate.
    hairline=1.545+.101*np.clip((-r[h2b,1]+.06)/.20,0,1)
    head_skin_fade=np.clip((hairline-y_rest+.002)/.014,0,1)
    lateral=np.clip((np.abs(r[h2b,0])-.045)/.030,0,1)
    low=np.clip((1.548-y_rest)/.035,0,1)
    skinstrength*=1-lateral*low*(1-skinlike)
    confidence[h2b]=skinstrength*np.clip((y_rest-1.432)/.046,0,1)*head_skin_fade
    hair=np.zeros(len(r),np.float32);hair[h2b]=hair_pixel.astype(np.float32)*np.clip((cos+.08)/.35,0,1)
    observed=np.zeros(len(r),np.float32);observed[h2b]=strength
    mask=None
    if mattes is not None:
        source_id=str(fit["image_sha256"])
        art=mattes.get(source_id)
        if art is None or art["size"]!=[width,height]:raise ValueError("Missing exact image-bound skin matte")
        matte=polygon_matte(width,height,art["polygon"],art["feather"])
        for poly in art.get("extras",[]):matte=np.maximum(matte,polygon_matte(width,height,poly,9))
        mask=bpy.data.images.new("Artist skin matte "+reference.name,width,height,alpha=True,float_buffer=True)
        mask.colorspace_settings.name="Non-Color"
        rgba=np.ones((height,width,4),np.float32);rgba[:,:,:3]=matte[::-1,:,None]
        mask.pixels.foreach_set(rgba.ravel());mask.pack()
    image.pack()
    report={"source_visible_vertices":int(vis.sum()),"texture_blend_vertices":int(np.count_nonzero(confidence)),
            "hairline_reference_vertices":int(np.count_nonzero(hair))}
    return photo_uv,confidence,hair,observed,image,mask,report

def bind_photo(obj,cache,fit_path,reference,map_path,side_fit=None,side_reference=None,matte_file=None):
    mapping=np.load(map_path,allow_pickle=False);fit=np.load(fit_path,allow_pickle=False)
    if not np.allclose(mapping["identity"],cache["identity"],atol=1e-7):
        raise ValueError("Photo/body identity mismatch")
    h2b=mapping["head_to_body"];f=cache["faces"];r=blender_space(cache["rest"]);mesh=obj.data
    actual=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get("vertex_index",actual)
    if not np.array_equal(actual.reshape(-1,3),f):raise ValueError("Mesh topology mismatch")
    b2h=np.full(len(r),-1);b2h[h2b]=np.arange(len(h2b))
    headfaces=b2h[f];subset=np.all(headfaces>=0,axis=1)
    if set(map(tuple,np.sort(headfaces[subset],axis=1)))!=set(map(tuple,np.sort(fit["faces"],axis=1))):
        raise ValueError("Head topology mismatch")
    mattes=json.loads(matte_file.read_text())["views"] if matte_file else None
    front=view_data(cache,fit_path,reference,h2b,mattes)
    uv1,c1,hair,observed,image1,mask1,report1=front
    side=None
    if side_fit is not None:
        if side_reference is None:raise ValueError("Side photo required")
        sf=np.load(side_fit,allow_pickle=False)
        if not np.array_equal(sf["identity"],fit["identity"]):
            raise ValueError("Front and side must have exactly the same shared identity")
        side=view_data(cache,side_fit,side_reference,h2b,mattes)
        uv2,c2,_,_,image2,mask2,report2=side
        # Prefer the frontal source on its visible surface; smoothly fill
        # lateral areas from the side view. Confidence remains bounded.
        w2=c2*np.power(1-c1,1.25)
        coverage=np.clip(c1+w2,0,1)
        ratio=w2/np.maximum(c1+w2,1e-8)
    else:
        coverage=c1;ratio=np.zeros_like(c1);w2=np.zeros_like(c1)
    uv=mesh.uv_layers.new(name="ReferencePhotoFront");uv.data.foreach_set("uv",uv1[f].ravel())
    if side is not None:
        uvside=mesh.uv_layers.new(name="ReferencePhotoSide");uvside.data.foreach_set("uv",uv2[f].ravel())
    attr=mesh.attributes.new(name="photo_confidence",type="FLOAT",domain="POINT");attr.data.foreach_set("value",coverage)
    sr=mesh.attributes.new(name="photo_side_ratio",type="FLOAT",domain="POINT");sr.data.foreach_set("value",ratio)
    for name,values in (("photo_front_weight",c1),("photo_side_weight",w2)):
        a=mesh.attributes.new(name=name,type="FLOAT",domain="POINT");a.data.foreach_set("value",values)
    m=mesh.materials[0];tree=m.node_tree;n=tree.nodes;l=tree.links
    ramp=next(x for x in n if x.bl_idname=="ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color=(.31,.17,.11,1);ramp.color_ramp.elements[1].color=(.42,.245,.17,1)
    if mattes is not None:
        # Art-directed fallback near excluded photo hair: central frontal skin
        # linear RGB medians ~(.60,.38,.29); retain mild procedural variation.
        ramp.color_ramp.elements[0].color=(.47,.28,.21,1)
        ramp.color_ramp.elements[1].color=(.62,.37,.28,1)
    link=next(x for x in l if x.from_node==ramp);dest=link.to_socket;l.remove(link)
    def image_nodes(mat,mult):
        nodes=mat.node_tree.nodes;links=mat.node_tree.links
        def sample(name,img):
            coord=nodes.new("ShaderNodeUVMap");coord.uv_map=name
            tex=nodes.new("ShaderNodeTexImage");tex.image=img;tex.extension="CLIP"
            links.new(coord.outputs["UV"],tex.inputs["Vector"]);return tex.outputs["Color"]
        col=sample("ReferencePhotoFront",image1)
        if mattes is not None:
            def math(op,a,b):
                q=nodes.new("ShaderNodeMath");q.operation=op
                links.new(a,q.inputs[0])
                if isinstance(b,(int,float)):q.inputs[1].default_value=b
                else:links.new(b,q.inputs[1])
                return q.outputs[0]
            def weight(name,uv,mask):
                attr=nodes.new("ShaderNodeAttribute");attr.attribute_name=name
                return math("MULTIPLY",attr.outputs["Fac"],sample(uv,mask))
            wf=weight("photo_front_weight","ReferencePhotoFront",mask1)
            total=wf
            if side is not None:
                ws=weight("photo_side_weight","ReferencePhotoSide",mask2)
                total=math("ADD",wf,ws);ratio=math("DIVIDE",ws,math("MAXIMUM",total,1e-6))
                blend=nodes.new("ShaderNodeMixRGB");links.new(ratio,blend.inputs[0]);links.new(col,blend.inputs[1]);links.new(sample("ReferencePhotoSide",image2),blend.inputs[2]);col=blend.outputs[0]
            return col,math("MULTIPLY",math("MINIMUM",total,1),mult)
        if side is not None:
            sec=sample("ReferencePhotoSide",image2)
            blend=nodes.new("ShaderNodeMixRGB");a=nodes.new("ShaderNodeAttribute");a.attribute_name="photo_side_ratio"
            links.new(a.outputs["Fac"],blend.inputs[0]);links.new(col,blend.inputs[1]);links.new(sec,blend.inputs[2]);col=blend.outputs[0]
        attr_n=nodes.new("ShaderNodeAttribute");attr_n.attribute_name="photo_confidence"
        sm=nodes.new("ShaderNodeMath");sm.operation="MULTIPLY";sm.inputs[1].default_value=mult
        links.new(attr_n.outputs["Fac"],sm.inputs[0])
        return col,sm.outputs[0]
    col,w=image_nodes(m,.94)
    mix=n.new("ShaderNodeMixRGB");l.new(w,mix.inputs[0]);l.new(ramp.outputs["Color"],mix.inputs[1]);l.new(col,mix.inputs[2]);l.new(mix.outputs[0],dest)
    bs=n.get("Principled BSDF");bs.inputs["Subsurface Weight"].default_value=.09;bs.inputs["Subsurface Scale"].default_value=.0022
    lm=mesh.materials[1];nodes=lm.node_tree.nodes;links=lm.node_tree.links
    col2,w2=image_nodes(lm,.47)
    lm_bs=nodes.get("Principled BSDF");m2=nodes.new("ShaderNodeMixRGB");m2.inputs[1].default_value=(.32,.135,.115,1)
    links.new(w2,m2.inputs[0]);links.new(col2,m2.inputs[2]);links.new(m2.outputs[0],lm_bs.inputs["Base Color"])
    lm_bs.inputs["Roughness"].default_value=.46
    summary={"front":report1,"coverage_vertices":int(np.count_nonzero(coverage)),"side_aspect_vertices":int(np.count_nonzero(ratio>.1))}
    if side is not None:summary["side"]=report2
    print(summary,flush=True)
    return hair,observed
