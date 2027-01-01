"hieroglyphs the matcher should know: (1) one sign broken across a gap, for naming; (2) whole made-up inscription walls, for joining"
import os,unicodedata
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
FONT=os.environ.get('SIGN_FONT','work/NotoSansEgyptianHieroglyphs-Regular.ttf')     # open licence (OFL)
def signs(h=160):
    f=ImageFont.truetype(FONT,h);o=[];nm=[]
    for x in range(0x13000,0x1342f):
        n=unicodedata.name(chr(x),'')
        if not n:continue
        I=Image.new('L',(h*5,h*3),0);ImageDraw.Draw(I).text((h,h//2),chr(x),font=f,fill=255);a=np.array(I);p=np.argwhere(a>60)
        if len(p)<30:continue
        (a0,b0),(a1,b1)=p.min(0),p.max(0)+1;o.append(a[a0:a1,b0:b1]);nm.append(n.split()[-1])
    return o,nm
def put(C,g,x,y,s,w):
    "draw sign g (160 px em) on canvas C at scale s, line weight w px"
    H,W=max(3,int(g.shape[0]*s)),max(3,int(g.shape[1]*s));a=cv.resize(g,(W,H),interpolation=cv.INTER_AREA).astype(np.float32)/255
    a=np.clip(a*w,0,1);y,x=int(y),int(x);y0,x0=max(0,y),max(0,x);y1,x1=min(C.shape[0],y+H),min(C.shape[1],x+W)
    if y1>y0 and x1>x0:C[y0:y1,x0:x1]=np.maximum(C[y0:y1,x0:x1],a[y0-y:y1-y,x0-x:x1-x])
def broken(G,rng,S=64):
    "one sign lying across a seam between two blocks, level seam or upright. returns 3,S,S picture, vertical flag, sign number"
    k=int(rng.integers(len(G)));g=G[k];P=S*4;C=np.zeros((P,P),np.float32);big=rng.uniform(70,210);s=big/max(g.shape);w=rng.uniform(.8,2.2);h,wd=g.shape[0]*s,g.shape[1]*s;v=rng.random()<.5
    off=rng.uniform(-.38,.38);cx,cy=P/2+(rng.uniform(-30,30) if v else off*wd),P/2+(off*h if v else rng.uniform(-30,30));flip=rng.random()<.5;put(C,g[:,::-1] if flip else g,cx-wd/2,cy-h/2,s,w)
    for _ in range(int(rng.integers(0,6))):                       # neighbours, placed clear of the sign
        q=G[rng.integers(len(G))];t=s*rng.uniform(.6,1.1);a=rng.uniform(0,2*np.pi);R=.62*(max(h,wd)+max(q.shape)*t);put(C,q,cx+R*np.cos(a)-q.shape[1]*t/2,cy+R*np.sin(a)-q.shape[0]*t/2,t,w)
    if rng.random()<.5:
        for d in(-1,1):x=int(cx+d*wd*.62+d*8);C[:,max(0,x):max(0,x)+2]=1
    i=cv.resize(C,(S,S),interpolation=cv.INTER_AREA);y,x=np.mgrid[:S,:S].astype(np.float32);u,z=(y,x) if v else (x,y);ga=rng.uniform(0,5);sl=rng.normal(0,.07);r=lambda:np.cumsum(rng.normal(0,.25,S));m=S/2
    zi=z.astype(int);A=u<m-ga/2+sl*(z-m)+(r()-0)[zi]*.5;B=u>m+ga/2+rng.normal(0,.07)*(z-m)+r()[zi]*.5;B&=~A;n=i+np.clip(rng.normal(0,.05,i.shape),0,1);return np.stack([n*(A|B),A,B]).astype(np.float32),v,k
def wall(G,rng,H=1900,W=2400):
    "columns of signs between rulings, sized like carved texts (4 to 13 cm signs at 1.18 px/mm)"
    C=np.zeros((H,W),np.float32);x=20;wt=rng.uniform(.8,2)
    while x<W-60:
        q=rng.uniform(55,165);y=20.
        while y<H-20:
            row=[G[rng.integers(len(G))]];t=q*.82/160
            if row[0].shape[1]<80 and rng.random()<.7:row.append(G[rng.integers(len(G))])
            tw=sum(r.shape[1] for r in row)*t+6*(len(row)-1);f=min(1,q*.86/tw);hh=max(r.shape[0] for r in row)*t*f;xx=x+(q-tw*f)/2
            for r in row:put(C,r,xx,y+(hh-r.shape[0]*t*f)/2,t*f,wt);xx+=r.shape[1]*t*f+6*f
            y+=hh+rng.uniform(5,14)
        x+=q;cv.line(C,(int(x),0),(int(x),H),1,int(rng.integers(1,4)))
        if rng.random()<.06:x+=rng.uniform(60,300)
    for _ in range(int(rng.integers(0,3))):y=int(rng.integers(0,H));C[y:y+int(rng.integers(20,60))]=0;cv.line(C,(0,y),(W,y),1,2)
    return 1-C
