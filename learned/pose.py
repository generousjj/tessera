import sys
from seam import *
from hub import hubs,scores
def fit(za,zb):
    a0,b0=za.mean(),zb.mean();r=np.vdot(zb-b0,za-a0);r/=abs(r)+1e-9;return r,a0-r*b0
def inside(poly,z):
    import cv2 as cv
    c=np.stack([poly.real,poly.imag],1).astype(np.float32);return np.array([cv.pointPolygonTest(c,(float(p.real),float(p.imag)),True) for p in z])
@torch.no_grad()
def hyps(E,fr,i,j,K=(6,10,16),top=6,stride=2,hb=None):
    "candidate placements of j against i, with room left for worn-away edge"
    A=E[i][0]@E[j][1].T;A=A if hb is None else A-(hb[i][0][:,None]+hb[j][1][None])/2;n,m=A.shape;pa=fr[i]['pts'][::stride]@[1,1j];na=fr[i]['nrm'][::stride]@[1,1j];pb=(fr[j]['pts'][::stride]@[1,1j])[::-1]
    D=A[torch.arange(n)[:,None],(torch.arange(n)[:,None]+torch.arange(m))%m];out=[]
    for k in K:
        k=min(k,n,m);C=torch.cat([torch.zeros(1,m),torch.cat([D,D[:k]],0).cumsum(0)],0);V=(C[k:k+n]-C[:n])/k
        for _ in range(top):
            v,ix=V.flatten().max(0);s,t=int(ix)//m,int(ix)%m;V[max(0,s-4):s+5,:][:,[(t+d)%m for d in range(-4,5)]]=-9
            for d in range(-4,5):V[max(0,s-4):s+5,(t+d)%m]=-9
            q=np.arange(s,s+k);ia,ib=q%n,(s+t+np.arange(k))%m;w=-na[ia].mean();w/=abs(w)+1e-9
            r,sh=fit(pa[ia],pb[ib])
            for g in range(0,61,4):       # back off outward until the pieces stop overlapping
                z=pb*r+sh+w*g
                pen=max(inside(pa,z).max(),inside(z,pa).max())
                if pen<4:break
            # agreement of ALL facing edge under this placement, not just the matched run
            z=pb*r+sh+w*g;dd=np.abs(pa[:,None]-z[None]);jj=dd.argmin(1);nb=(fr[j]['nrm'][::stride]@[1,1j])[::-1]*r
            f=(dd[np.arange(n),jj]<45)&((na*np.conj(nb[jj])).real<-.5);sc=A[np.arange(n),jj].numpy()
            tot=float(np.clip(sc[f],-1,1).sum()) if f.any() else -9.
            out.append((tot/(f.sum()+8)*1. if f.any() else -9.,tot,int(f.sum()),float(v),r,sh+w*g,g,float(pen)))
    out.sort(key=lambda o:-o[0]*(o[2]+8)**.5 if o[7]<8 else 9);return out
if __name__=='__main__':
    torch.set_num_threads(1);R=pickle.load(open('prep/solved.pkl','rb'));fo=folds(R);k=int(sys.argv[1]);mode=sys.argv[2]
    f=flat(te:=[r for r in R if fo[r[0]]==k]);net=Enc(mode);net.load_state_dict(torch.load(f'out/{mode}_{k}.pt'));E=embed(net.eval(),f);hb=hubs(E) if len(sys.argv)>3 else None;e=[]
    for a,b in adj(te):
        h=hyps(E,f,a,b,hb=hb);c=f[b]['pts'].mean(0)@[1,1j];er=[(abs(np.degrees(np.angle(o[4]))),abs(c*o[4]+o[5]-c)) for o in h];size=f[b]['area']**.5
        good=[x<15 and y<max(40,.25*size) for x,y in er];e.append((good[0],any(good[:3]),any(good),h[0][6]))
    e=np.array(e,float);print('discounted' if hb else 'plain',mode,k,'pairs',len(e),'placement right: 1st guess %.2f, top3 %.2f, any %.2f; mean backoff %.0fpx'%tuple(e.mean(0)))
