"""Extract an artistic high-frequency band from the open 4K scan height map."""
import hashlib
from pathlib import Path
from PIL import Image, ImageFilter
import numpy as np

p=Path("assets/scan-source/Infinite-Level_02_Disp_NoSmoothUV-4096.jpg")
if hashlib.sha256(p.read_bytes()).hexdigest()!="937dea3ab1adea4624c9743ea0653fcb022235e6dcdebfb6e739b93f9d2a5cef":
    raise ValueError("Unexpected displacement reference")
img=Image.open(p).convert("L")
raw=np.asarray(img,dtype=np.float32)/255
low=np.asarray(img.filter(ImageFilter.GaussianBlur(7)),dtype=np.float32)/255
band=np.clip(.5+2.0*(raw-low),0,1)
out=p.parent/"scan-detail-band.png"
Image.fromarray(np.rint(band*255).astype(np.uint8)).save(out)
print(out,img.size,float(np.std(band)),hashlib.sha256(out.read_bytes()).hexdigest())

# Diffuse high-frequency tint, neutral-centered (non-color data). Avoid transferring
# broad, baked illumination and mismatched beard/neck color patches.
col=p.parent/"Map-COL.jpg"
if hashlib.sha256(col.read_bytes()).hexdigest()!="e976d73b31407f8d0967412bf468019ed26a5d5a32cf5811aabff7e816458a65":
    raise ValueError("Unexpected color map")
photo=Image.open(col).convert("RGB")
raw=np.asarray(photo,dtype=np.float32)/255
blur=np.asarray(photo.filter(ImageFilter.GaussianBlur(9)),dtype=np.float32)/255
high=np.clip(.5+1.4*(raw-blur),0,1)
path=p.parent/"scan-color-detail.png"
Image.fromarray(np.rint(high*255).astype(np.uint8)).save(path)
print(path,hashlib.sha256(path.read_bytes()).hexdigest())
