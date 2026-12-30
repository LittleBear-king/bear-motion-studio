"""Small bind-space resting lip correction; never modifies teeth or oral meshes."""
import numpy as np
from scipy.spatial import cKDTree


def resting_lip_offset(rest,upper,lower,skin,amount_mm):
    if not 0<=amount_mm<=1.5:raise ValueError('Resting lip contact must be within 0–1.5 mm')
    result=np.zeros_like(rest)
    if amount_mm==0:return result
    upper=np.asarray(upper);lower=np.asarray(lower);skin=np.asarray(skin)
    r=rest[skin];du,_=cKDTree(rest[upper]).query(r);dl,_=cKDTree(rest[lower]).query(r)
    nearest=np.minimum(du,dl);direction=np.where(du<dl,-.30,.70)
    # Keep mouth corners fixed and taper correction into the adjacent skin.
    mid=(rest[np.r_[upper,lower],0].min()+rest[np.r_[upper,lower],0].max())/2
    half=max((rest[np.r_[upper,lower],0].max()-rest[np.r_[upper,lower],0].min())/2,.001)
    x=np.clip(1-((r[:,0]-mid)/half)**4,0,1);near=np.clip(1-nearest/.005,0,1);near=near*near*(3-2*near)
    result[skin,1]=direction*near*x*amount_mm*.001
    return result


def resting_gate(jaw,pressor):
    a=np.clip(1-jaw/.035,0,1);return a*a*(3-2*a)*np.clip(1-pressor/.45,0,1)
