import sys
from pose import *
@torch.no_grad()
def cands(E,hb,fr,i,j,stride=2):
    "placements + evidence for each: how much edge faces, how well paint/shape agree, paint contrast along the seam"
    Raw=E[i][0]@E[j][1].T;Dis=Raw-(hb[i][0][:,None]+hb[j][1][None])/2;n,m=Raw.shape;A,B=fr[i],fr[j]
    c=lambda x:x[::stride]@[1,1j];pa,na=c(A['pts']),c(A['nrm']);pb,nb=c(B['pts'])[::-1],c(B['nrm'])[::-1]
    ca=A['strip'][::stride,:3,0:2,9:15].astype(np.float32).mean((2,3));cb=B['strip'][::stride,:3,0:2,9:15].astype(np.float32).mean((2,3))[::-1]
    R,Di=Raw.numpy(),Dis.numpy();rows=[];poses=[];ix0=np.arange(n)
    for M,tp in((Raw,8),(Dis,8)):
        D=M[torch.arange(n)[:,None],(torch.arange(n)[:,None]+torch.arange(m))%m]
        for k in(6,10,16):
            k=min(k,n,m);C=torch.cat([torch.zeros(1,m),torch.cat([D,D[:k]],0).cumsum(0)],0);V=((C[k:k+n]-C[:n])/k).numpy().copy()
            for rank in range(tp):
                s,t=divmod(int(V.argmax()),m);v=V[s,t];V[max(0,s-4):s+5][:,(t+np.arange(-4,5))%m]=-9;V[np.ix_(range(max(0,s-4),min(n,s+5)),(t+np.arange(-4,5))%m)]=-9
                q=np.arange(s,s+k);ia,ib=q%n,(s+t+np.arange(k))%m;w=-na[ia].mean();w/=abs(w)+1e-9;r,sh=fit(pa[ia],pb[ib]);rms=np.sqrt(np.mean(abs(pb[ib]*r+sh-pa[ia])**2))
                for g in range(0,61,6):
                    z=pb*r+sh+w*g;pen=max(inside(pa,z).max(),inside(z,pa).max())
                    if pen<4:break
                dd=np.abs(pa[:,None]-z[None]);jj=dd.argmin(1);d=dd[ix0,jj];f=(d<45)&((na*np.conj(nb[jj]*r)).real<-.5);nf=f.sum()
                if nf<3:continue
                x=ca[f];y=cb[jj[f]];df=np.abs(x-y).mean();con=(x.std(0).mean()+y.std(0).mean())/2;cor=(((x-x.mean(0))*(y-y.mean(0))).sum()/(np.sqrt(((x-x.mean(0))**2).sum()*((y-y.mean(0))**2).sum())+1e-3))
                p=pa[f];sv=np.linalg.svd(np.c_[(p-p.mean()).real,(p-p.mean()).imag],compute_uv=False)/np.sqrt(nf)
                rw,di=R[ix0,jj][f],Di[ix0,jj][f]
                rows.append([nf,nf/n,nf/m,rw.mean(),rw.sum(),(rw>.5).sum(),di.mean(),di.max(),np.maximum(di+.3,0).sum(),v,rank,k,M is Dis,g,pen,d[f].mean(),d[f].std(),rms,df,con,cor,cor*con,sv[1],sv[0]]);poses.append((r,sh+w*g,g,int(nf)))
    return np.array(rows,np.float32),poses
def load(k,R,fo):
    f=flat(te:=[r for r in R if fo[r[0]]==k]);net=Enc('both');net.load_state_dict(torch.load(f'out/both_{k}.pt'));E=embed(net.eval(),f);return te,f,E,hubs(E)
if __name__=='__main__':
    torch.set_num_threads(1);R=pickle.load(open('prep/solved.pkl','rb'));k=int(sys.argv[1]);te,f,E,hb=load(k,R,folds(R));o=[]
    for a,b in adj(te):
        X,P=cands(E,hb,f,a,b);c=f[b]['pts'].mean(0)@[1,1j];sz=f[b]['area']**.5
        y=np.array([abs(np.degrees(np.angle(p[0])))<15 and abs(c*p[0]+p[1]-c)<max(40,.25*sz) for p in P]);o.append((X,y))
    pickle.dump(o,open(f'out/place_{k}.pkl','wb'));print(k,len(o),'any right',np.mean([y.any() for _,y in o]))
