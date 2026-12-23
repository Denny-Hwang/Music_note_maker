import sys,json,random,subprocess,glob
import numpy as np
from PIL import Image,ImageDraw,ImageFont
FPS=10
kind,song,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
W,H=(1920,1080) if kind=="hd" else (640,360) if kind=="low" else (1280,720)
out=sys.argv[4] if len(sys.argv)>4 else f"vids/{kind}-{song}"
r=random.Random(seed)
pages=[np.asarray(Image.open(f).convert("RGB").resize((W,H),Image.LANCZOS)).astype(np.float32) for f in sorted(glob.glob(f"pages/{song}/p*.png"))]
if kind=="dark": pages=[255-p for p in pages]
if kind=="cream": pages=[p*np.array([.93,.89,.78],dtype=np.float32) for p in pages]   # 종이색 배경
if kind=="dim": pages=[p*.76 for p in pages]                                             # 어두운 회색 종이(최대 194)
if kind=="border":
    np_=[]
    for p in pages:
        bg=np.zeros((H,W,3),np.float32); bg[:]=(30,110,60)
        w,h=int(W*.66),int(H*.66)
        s=np.asarray(Image.fromarray(p.astype(np.uint8)).resize((w,h),Image.LANCZOS)).astype(np.float32)
        y,x=int(H*.08),(W-w)//2; bg[y:y+h,x:x+w]=s; np_.append(bg)
    pages=np_
def title(txt,bg,fg):
    im=Image.new("RGB",(W,H),bg); d=ImageDraw.Draw(im); f=ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",W//14)
    d.text((W*.2,H*.4),txt,fill=fg,font=f); return np.asarray(im).astype(np.float32)
# 지나가는 진행 표시들. u = 그 페이지에서 지난 시간 비율 (0~1)
def area(u,n=7): m=min(n-1,int(u*n)); return slice(int(H*.05),int(H*.82)),slice(int(W*(.06+m*.88/n)),int(W*(.06+(m+1)*.88/n)))
def over(img,s,color,a): o=img.copy(); o[s]=o[s]*(1-a)+np.array(color,np.float32)*a; return o
def karaoke(img,u):   # 지나간 음표·가사가 파랗게 바뀜
    o=img.copy(); s=(slice(int(H*.05),int(H*.82)),slice(0,int(W*(.06+.9*u)))); k=o[s]/255; o[s]=255*k+np.array((30,60,230),np.float32)*(1-k); return o
def spot(img,u):      # 지금 마디만 밝고 나머지는 어둡게
    o=img*.72; s=area(u); o[s]=img[s]; return o
def frame(img,u):     # 빨간 네모 테두리
    ys,xs=area(u); o=img.copy()
    for s in((slice(ys.start,ys.start+4),xs),(slice(ys.stop-4,ys.stop),xs),(ys,slice(xs.start,xs.start+4)),(ys,slice(xs.stop-4,xs.stop))): o[s]=(230,30,30)
    return o
def bar(img,x,color,w=4): o=img.copy(); o[int(H*.05):int(H*.82),int(x):int(x)+w]=color; return o
long=lambda u: u/.15*.4 if u<.15 else .4 if u<.85 else .4+(u-.85)/.15*.6  # 한 곳에 70% 동안 머묾
MARKS={
    "alpha":lambda i,u: over(i,area(u),(60,130,255),.35),
    "gray":lambda i,u: over(i,area(u),(120,120,120),.35),
    "blackbar":lambda i,u: bar(i,W*(.06+.9*u),(10,10,10)),
    "karaoke":karaoke,"spot":spot,"frame":frame,
    "stay":lambda i,u: over(i,area(long(u)),(255,220,0),.4),
    "staybar":lambda i,u: bar(i,W*(.06+.9*long(u)),(10,10,10)),
    "stuck":lambda i,u: over(i,area(.45),(255,220,0),.4),    # 페이지 내내 그 자리
}
order=list(range(len(pages)))
if kind=="repeat": order=[0,1,2,3,2,3]+order[4:]
seq=[("t",title("시험용 합창곡",(255,255,255),(20,20,20)),4.0)]
for i in order:
    d=r.uniform(1.6,2.4) if kind=="short" else r.uniform(3,5)
    seq.append((i,pages[i],d))
seq.append(("e",title("감사합니다",(0,0,0),(230,230,230)),3.0))
tr={"fade":.8,"fadewhite":1.0,"slide":.6}.get(kind,0)
ff=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-c:v","libx264","-preset","veryfast","-crf","30","-pix_fmt","yuv420p","-g","50",out+".mp4"],stdin=subprocess.PIPE)
segs=[];t=0;n=0
def emit(a):
    global n; ff.stdin.write(np.clip(a,0,255).astype(np.uint8).tobytes()); n+=1
if kind=="scroll":
    tall=np.concatenate([p[:int(H*.8)] for p in pages]); tot=int((tall.shape[0]-H)/ (H/6.0/FPS))
    for k in range(tot): y=int(k*H/6.0/FPS); emit(tall[y:y+H])
    segs=[{"page":i} for i in order]
else:
    for k,(pid,img,d) in enumerate(seq):
        nf=int(round(d*FPS)); nt=int(tr*FPS) if k<len(seq)-1 else 0
        st=n/FPS
        for f in range(nf-nt):
            a=img
            if pid not in("t","e") and kind=="highlight":
                a=img.copy(); m=int(f/(nf)*7); x0=int(W*(.06+m*.13)); a[int(H*.05):int(H*.82),x0:x0+int(W*.13)]*=np.array([1,.93,.45],dtype=np.float32)
            if pid not in("t","e") and kind=="playhead":
                a=img.copy(); x0=int(W*(.06+.9*f/nf)); a[int(H*.05):int(H*.82),x0:x0+5]=(230,30,30)
            if pid not in("t","e") and kind in MARKS: a=MARKS[kind](img,f/nf)
            emit(a)
        segs.append({"page":pid,"t0":st,"t1":(n-1)/FPS})
        if nt:
            nx=seq[k+1][1]
            for f in range(nt):
                u=(f+1)/(nt+1)
                if kind=="fade": emit(img*(1-u)+nx*u)
                elif kind=="fadewhite": emit((img*(1-2*u)+255*2*u) if u<.5 else (nx*(2*u-1)+255*(2-2*u)))
                else:
                    c=int(W*u); emit(np.concatenate([img[:,c:],nx[:,:c]],1))
ff.stdin.close(); ff.wait()
json.dump({"kind":kind,"song":song,"pages":len(pages),"dur":n/FPS,"segs":segs,"w":W,"h":H},open(out+".json","w"))
