import sys
import pickle,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HG
def D(k):return pickle.load(open(f'out/asm_{k}.pkl','rb'))
def rel(X):
    if not len(X):return X
    z=[X];
    for c in(3,7,24,26,8,20,28):z.append((X[:,c]-np.sort(X[:,c])[::-1][:3].mean())[:,None])
    return np.hstack(z)
def mat(d,q=None):
    X=np.vstack([rel(x[3]) for x in d if len(x[3])]);y=np.concatenate([x[4] for x in d if len(x[3])]);w=np.concatenate([np.full(len(x[3]),1/len(x[3])**.5) for x in d if len(x[3])]);return X,y,w
def train(ks,seeds=3):
    X,y,w=mat([x for k in ks for x in D(k)]);return [HG(max_iter=250,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=5,random_state=s,max_features=.4).fit(X,y,w) for s in range(seeds)]
def pred(M,X):return np.mean([m.predict_proba(rel(X))[:,1] for m in M],0) if len(X) else np.zeros(0)
if __name__=='__main__':
    al=[]
    for k in range(5):
        M=train([q for q in range(5) if q!=k]);d=D(k);T=[x for x in d if x[2]];N=[x for x in d if not x[2]];t1=t3=hit=0
        for x in T:
            p=pred(M,x[3]);o=np.argsort(-p);t1+=bool(len(o) and x[4][o[0]]);t3+=bool(x[4][o[:3]].any());hit+=x[4].any();al.append((p.max() if len(p) else 0,bool(len(o) and x[4][o[0]]),1,x[5],x[6],k,x[0]))
        for x in N:p=pred(M,x[3]);al.append((p.max() if len(p) else 0,False,0,0,x[6],k,x[0]))
        print(k,len(T),'proposed %.2f top1 %.2f top3 %.2f'%(hit/len(T),t1/len(T),t3/len(T)),flush=True)
    a=np.array(al,float);pickle.dump(a,open('out/asmcv.pkl','wb'));t=a[a[:,2]==1]
    print('all top1',t[:,1].mean());[print('true neighbours',l,'n',s.sum(),'top1 %.2f'%t[s,1].mean()) for l,s in(('1',t[:,3]==1),('2',t[:,3]==2),('3+',t[:,3]>2))]
    for lo in(.3,.5,.7,.8,.9):
        s=a[:,0]>=lo;st=t[:,0]>=lo;print(f'conf>={lo}: right-assembly fits {st.sum()}, placed right {t[st,1].mean():.2f}; wrong-assembly passing {(s&(a[:,2]==0)).sum()}/{(a[:,2]==0).sum()}')
