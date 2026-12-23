# 저작권 없는 무작위 SATB(+피아노) 악보를 만들어 페이지 이미지로 저장
import random,sys,os,io
import verovio
from PIL import Image
verovio.enableLog(verovio.LOG_OFF)
W,H=1920,1080
SYL="주 의 사 랑 내 맘 에 빛 나 라 온 세 상 기 쁨 노 래 하 며 찬 양 하 리 영 원 히 함 께 걸 어 가 네 새 날 을 여 소 서".split()
T={1:"eighth",2:"quarter",4:"half",8:"whole"}
def note(st,oc,d,chord=False,ly=None):
    x="<note>"+("<chord/>" if chord else "")+f"<pitch><step>{st}</step><octave>{oc}</octave></pitch><duration>{d}</duration><voice>1</voice><type>{T[d]}</type>"
    if ly: x+=f"<lyric><syllabic>single</syllabic><text>{ly}</text></lyric>"
    return x+"</note>"
def song(seed,style,nm,lyr=None):
    r=random.Random(seed); L=random.Random(lyr if lyr is not None else seed*77); fifths=r.choice([-3,-2,-1,0,1,2])
    rng={"S":(30,38),"A":(26,33),"T":(28,36),"B":(16,23)}  # diatonic index 7*oct+step
    st="CDEFGAB"
    pos={v:sum(rng[v])//2 for v in rng}
    rh=[r.choices([[2,2,2,2],[4,2,2],[2,2,4],[1,1,2,2,2],[8],[4,4],[2,1,1,4]],[6,3,3,3,1,2,2])[0] for _ in range(nm)]
    P=[]
    def meas(i,clef,body):
        a=""
        if i==0: a=f"<attributes><divisions>2</divisions><key><fifths>{fifths}</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>{clef[0]}</sign><line>{clef[1]}</line></clef></attributes>"
        return f'<measure number="{i+1}">{a}{body}</measure>'
    for v in "SATB":
        ms=""
        for m in range(nm):
            b=""
            if r.random()<.05: b="<note><rest measure='yes'/><duration>8</duration><voice>1</voice><type>whole</type></note>"
            else:
                for d in (rh[m] if r.random()<.75 else r.choice([[2,2,2,2],[4,4],[4,2,2]])):
                    pos[v]=max(rng[v][0],min(rng[v][1],pos[v]+r.choice([-2,-1,-1,0,1,1,2])))
                    b+=note(st[pos[v]%7],pos[v]//7,d,ly=L.choice(SYL))
            ms+=meas(m,("F",4) if v=="B" else ("G",2),b)
        P.append((v,ms))
    if style=="piano":
        for v,base,c in (("RH",28,("G",2)),("LH",18,("F",4))):
            ms=""
            for m in range(nm):
                b=""
                for d in r.choice([[2,2,2,2],[1]*8,[4,4]]):
                    n=base+r.randint(0,6)
                    b+=note(st[n%7],n//7,d)
                    if v=="RH": b+=note(st[(n+2)%7],(n+2)//7,d,True)+note(st[(n+4)%7],(n+4)//7,d,True)
                ms+=meas(m,c,b)
            P.append((v,ms))
    x='<?xml version="1.0"?><score-partwise version="3.1"><part-list><part-group number="1" type="start"><group-symbol>bracket</group-symbol></part-group>'
    for i,(v,_) in enumerate(P): x+=f'<score-part id="P{i}"><part-name>{v}</part-name></score-part>'
    x+='<part-group number="1" type="stop"/></part-list>'+"".join(f'<part id="P{i}">{ms}</part>' for i,(_,ms) in enumerate(P))+"</score-partwise>"
    return x
def render(seed,style,nm,outdir,lyr=None,first=1,w=W,h=H,scale=None,just=True):
    tk=verovio.toolkit(); scale=scale or (62 if style=="piano" else 80)
    tk.setOptions({"pageWidth":int(w*100/scale),"pageHeight":int(h*100/scale),"scale":scale,"header":"none","footer":"none","pageMarginTop":50,"pageMarginBottom":50,"pageMarginLeft":100,"pageMarginRight":100,"breaks":"auto","justifyVertically":just,"staffLineWidth":0.2,"lyricSize":4.5,"barLineWidth":0.35})
    tk.loadData(song(seed,style,nm,lyr)); n=tk.getPageCount(); os.makedirs(outdir,exist_ok=True)
    for f in (os.listdir(outdir) if first==1 else []): os.remove(f"{outdir}/{f}")
    fs=[]
    for p in range(1,n+1):
        f=f"{outdir}/p{p+first-1:02d}.svg"; open(f,"w").write(tk.renderToSVG(p)); fs.append(f)
    import subprocess; subprocess.run(["node","svg2png.js",*fs],check=True)
    print(outdir,n)
if __name__=="__main__":
    s=int(sys.argv[1]); style=sys.argv[2]
    if style=='verse':
        for k in range(3): render(s,'satb',14,f'pages/verse{s}',lyr=100+k,first=1+k*3)
    else: render(s,style,int(sys.argv[3]),f"pages/{style}{s}")
