import json,pickle,re,collections,numpy as np
S=pickle.load(open('prep/solved.pkl','rb'))
n=lambda s:int(s.split('_')[1])
own={n(f['id']):int(re.search(r'group_(\d+)',g)[1]) for g,fs,a in S for f in fs}
K=sorted(own);O=[n(f['id']) for r in pickle.load(open('prep/open.pkl','rb')) for f in r[1]]
span=collections.defaultdict(list);[span[own[k]].append(k) for k in K]
def groups(i):
    "catalogue groups a loose id can belong to: strictly inside one -> that one, else both neighbours and any missing between"
    lo=max(k for k in K if k<i);hi=min(k for k in K if k>i);return list(range(own[lo],own[hi]+1))
if __name__=='__main__':
    multi=collections.Counter(re.search(r'group_(\d+)',g)[1] for g,_,_ in S);print('groups split into several puzzles',{k:v for k,v in multi.items() if v>1})
    print('ids contiguous per group?',all(not any(own[k]!=g for k in K if s[0]<k<s[-1]) for g,s in span.items()))
    print({i:groups(i) for i in O})
    P=json.load(open('open_pairs.json'));use=sorted({x for r in P for x in r[1:3]});ov=lambda a,b:bool(set(groups(a))&set(groups(b)))
    ids=[i for i in O if i not in(784,786,789)];al=[ov(a,b) for x,a in enumerate(ids) for b in ids[x+1:]]
    y=[ov(n(r[1]),n(r[2])) for r in P];print('chance',np.mean(al));[print('top',k,np.mean(y[:k])) for k in(10,20,40,80,220)]
    rng=np.random.default_rng(0)
    # permutation: shuffle ids over pieces, keeps the graph structure of the predictions
    T=[]
    for _ in range(3000):
        m=dict(zip(ids,rng.permutation(ids)));T.append(np.mean([ov(m[n(r[1])],m[n(r[2])]) for r in P[:20]]))
    print('p top20',np.mean(np.array(T)>=np.mean(y[:20])))
    for r in P[:20]:print(r[0],n(r[1]),n(r[2]),groups(n(r[1])),groups(n(r[2])))
