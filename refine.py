import json,numpy as np,cv2 as cv,base64
from scipy.spatial import cKDTree
from pathlib import Path
ims,rows=json.JSONDecoder().raw_decode(Path('review.html').read_text().split('const [images,pairs]=')[1])[0]
imgs={k:cv.imdecode(np.frombuffer(base64.b64decode(v.split(',')[1]),np.uint8),-1) for k,v in ims.items()}
def contour(a):
 c=max(cv.findContours((a[:,:,3]>120).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0],key=cv.contourArea)[:,0]
 return c[:,0]+1j*c[:,1]
def xy(z):return np.c_[z.real,z.imag]
p={k:contour(a) for k,a in imgs.items()}
tree={k:cKDTree(xy(v)) for k,v in p.items()}
out=[]
for row in rows:
 cost,a,b,r,x,y,e,L,col=row
 z=p[b]*np.exp(1j*r)+x+1j*y
 d,j=tree[a].query(xy(z))
 good=d<4
 runs=np.split(np.arange(len(z)*2),np.flatnonzero(~np.tile(good,2))+1)
 idx=max(runs,key=len)[:-1]%len(z)
 if len(idx)<70:continue
 pts=xy(z[idx]); bend=np.linalg.svd(pts-pts.mean(0),compute_uv=False)[1]/np.sqrt(len(idx))
 score=len(idx)*min(1,bend/5)/(1+col/18+np.mean(d[idx])/3)
 out.append([round(float(score),3),*row[1:],len(idx),round(float(bend),2)])
out.sort(reverse=True);print(len(out),out[:3]);Path('refined.json').write_text(json.dumps(out))
template=Path(__file__).with_name('viewer.html').read_text()
Path('Tessera.html').write_text(template.replace('Lower is better','Higher is better').replace('/*DATA*/',json.dumps([{},out])).replace('/*BOXES*/null',Path('boxes.json').read_text()))
