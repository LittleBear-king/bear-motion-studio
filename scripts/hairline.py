"""Artist-authored scalp field and source-view skin matte, independent of hair pixels."""
import numpy as np

def smoothstep(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)

def scalp_density(points):
    x,y,z=np.moveaxis(points,-1,0)
    # Head coordinates in m; coherent asymmetric mini-scales at the root edge.
    anterior=np.clip((-y+.065)/.205,0,1)
    threshold=1.548+.105*anterior-.005*np.exp(-(x/.023)**2)*anterior
    threshold+=.0018*np.sin(x*125+y*65)+.0012*np.sin(x*256-y*132)
    return smoothstep((z-threshold)/.012)

def polygon_matte(width,height,points,feather=10):
    """Interior-only feather; no interpolation outside the artist's skin polygon."""
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all() or feather<=0:
        raise ValueError('invalid matte polygon')
    y,x=np.mgrid[:height,:width]+.5
    inside=np.zeros((height,width),bool);dist=np.full((height,width),np.inf)
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        dx,dy=b-a
        if dy:inside^=((a[1]>y)!=(b[1]>y))&(x<(dx*(y-a[1])/dy+a[0]))
        length=dx*dx+dy*dy
        if length:
            t=np.clip(((x-a[0])*dx+(y-a[1])*dy)/length,0,1)
            dist=np.minimum(dist,np.hypot(x-a[0]-t*dx,y-a[1]-t*dy))
    return (inside*smoothstep(dist/feather)).astype(np.float32)
