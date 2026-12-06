"""Pinned CHASE_DB1 inputs and image-only field-of-view rule."""
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from scipy.ndimage import label,binary_fill_holes

ARCHIVE_HASH='bb750b73633492d700e56d91578ee3cdb7e4dbd08279e7465583e9efd26790b6'
IDS=tuple(f'Image_{n:02}{eye}' for n in range(1,15) for eye in 'LR')

class Chase:
    def __init__(self, src, checks):
        self.src=Path(src)
        self.checks=checks
        self.zip=None
        if self.src.is_file():
            assert sha256(self.src.read_bytes()).hexdigest()==ARCHIVE_HASH, 'Archive checksum mismatch'
            self.zip=ZipFile(self.src)
            assert set(self.zip.namelist())==set(checks) and len(self.zip.namelist())==84
        for name,expected in checks.items():
            assert sha256(self.raw(name)).hexdigest()==expected, f'Wrong dataset file: {name}'
    def raw(self,name):
        return self.zip.read(name) if self.zip else (self.src/name).read_bytes()
    def image(self,i):
        with Image.open(io.BytesIO(self.raw(i+'.jpg'))) as im:
            assert im.mode=='RGB' and im.size==(999,960)
            return np.array(im)
    def masks(self,i):
        masks=[]
        for n in ('1st','2nd'):
            with Image.open(io.BytesIO(self.raw(i+f'_{n}HO.png'))) as im:
                assert im.mode=='1' and im.size==(999,960)
                m=np.array(im,dtype=bool)
                assert m.any() and not m.all()
                masks.append(m)
        return masks

def fov_for(rgb):
    lab,n=label(rgb.max(axis=2)>16)
    hist=np.bincount(lab.ravel(),minlength=n+1);hist[0]=0
    fov=binary_fill_holes(lab==hist.argmax())
    assert .60 < fov.mean() < .75
    return fov

def endpoint_supported(mask,pt):
    y,x=pt
    ly,hy=max(0,y-2),min(mask.shape[0],y+3)
    lx,hx=max(0,x-2),min(mask.shape[1],x+3)
    yy,xx=np.ogrid[ly:hy,lx:hx]
    return bool((mask[ly:hy,lx:hx]&((yy-y)**2+(xx-x)**2<=4)).any())
