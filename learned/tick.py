import sys
from rend import *
def seamzoom(parts,i,j,half=230,s=3.):
    "native-res view centred on the seam between parts i and j, plus a version that brings out thin dark strokes"
    P=[(np.stack([c.real,c.imag],1)) for c in [np.array([p@[1,1j] for p in F[parts[k][0]]['pts']])*parts[k][1]+parts[k][2] for k in(i,j)]]
    d,q=cKDTree(P[1]).query(P[0]);m=P[0][d<40];u=np.linalg.svd(m-m.mean(0),full_matrices=False)[2][0];t=(m-m.mean(0))@u;o=[]
    for c in(np.percentile(t,22),np.percentile(t,50),np.percentile(t,78)):
        z=m.mean(0)+u*c;parts2=[(a,r,T-(z[0]-half)-1j*(z[1]-half)) for a,r,T in parts];S=int(2*half*s);O=np.full((S,S,3),62,np.float32)
        for a,r,T in parts2:
            im_,of=im(a);tt=(of*r+T)*s;M=np.float32([[r.real*s,-r.imag*s,tt.real],[r.imag*s,r.real*s,tt.imag]]);al=im_[...,3:].astype(np.float32)/255;pm=np.dstack([im_[...,:3]*al,al]).astype(np.float32);w=cv.warpAffine(pm,M,(S,S),flags=cv.INTER_CUBIC);O=O*(1-w[...,3:])+w[...,:3]
        O=O.clip(0,255).astype(np.uint8);O=cv.resize(O,(660,660),interpolation=cv.INTER_AREA);l=cv.cvtColor(O,cv.COLOR_BGR2LAB);l[...,0]=cv.createCLAHE(4,(6,6)).apply(l[...,0]);o.append(np.vstack([O,cv.cvtColor(l,cv.COLOR_LAB2BGR)]))
    return np.hstack(o)
from scipy.spatial import cKDTree
F={f['id']:f for r in S for f in r[1]};F.update({f['id']:f for r in pickle.load(open('prep/open.pkl','rb')) for f in r[1]})
if __name__=='__main__':
    g,parts=pickle.load(open('out/chain107.pkl','rb'));ix={p[0]:k for k,p in enumerate(parts)}
    cv.imwrite('tk1.jpg',seamzoom(parts,ix['RPf_00927'],ix['RPf_00919']));cv.imwrite('tk2.jpg',seamzoom(parts,ix['RPf_00927'],ix['RPf_00932'],half=170))
