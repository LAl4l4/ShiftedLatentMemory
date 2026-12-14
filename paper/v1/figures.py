"""Draw the vector figures using the paired measurements in windows.npz."""
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor as color
from math import atan2,cos,sin
from analysis import ROOT,sides,gain
import csv
ink="#152E40"; gray="#445D6E"; line="#D8E1E6"; blue="#105D92"; red="#B34F1F"; green="#00776E"
def make(name,w,h):
    global c
    c=canvas.Canvas(str(ROOT/(name+".pdf")),pagesize=(w,h),invariant=1)
    c.setTitle(name)
    c.setAuthor("Qiran Li")
def text(x,y,s,size=8,col=ink,align="left",bold=False):
    c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
    c.setFillColor(color(col))
    {"left":c.drawString,"center":c.drawCentredString,"right":c.drawRightString}[align](x,y,s)
def rule(x,y,x1,y1,col=line,w=.6,dash=False):
    c.setLineWidth(w)
    c.setStrokeColor(color(col))
    if dash: c.setDash(3,2)
    c.line(x,y,x1,y1)
    c.setDash()
def dot(x,y,col,square=False,r=2.5):
    c.setFillColor(color(col)); c.setLineWidth(.6); c.setStrokeColor(color("#ffffff"))
    if square: c.rect(x-r,y-r,2*r,2*r,stroke=1,fill=1)
    else: c.circle(x,y,r,stroke=1,fill=1)
def arrow(x,y,u,v,col=gray):
    rule(x,y,u,v,col,.95)
    a=atan2(v-y,u-x)
    for b in [a-.47,a+.47]:rule(u,v,u-4*cos(b),v-4*sin(b),col,.95)
def rect(x,y,w,h,fill,stroke=None):
    c.setFillColor(color(fill)); c.setStrokeColor(color(stroke or fill)); c.setLineWidth(.7)
    c.rect(x,y,w,h,fill=1,stroke=1)
def graph():
    make("capacity",233,164)
    text(2,154,"NLL reduction from frozen (millinats/token)",8.6,ink,bold=True)
    X=lambda i:19+39.8*i
    Y=lambda v:26+(v-5.5)*9.25
    for val in (6,8,10,12,14):
        rule(15,Y(val),224,Y(val))
        text(11,Y(val)-2.7,str(val),8,gray,"right")
    for i,n in enumerate(sides):
        text(X(i),15,str(n)+"²",8,gray,"center")
    text(118,2,"Leaf rows in the deployed table",8.2,ink,"center")
    for t,p,col,sy,label,xx,yy in [
        ("oracle","hier",blue,True,"Current, hierarchical",131,139),
        ("oracle","flat",red,True,"Current, flat",131,127),
        ("strict","hier",blue,False,"Early, hierarchical",28,139),
        ("strict","flat",red,False,"Early, flat",28,127)]:
        pts=[(X(i),Y(gain(t,p,n).mean())) for i,n in enumerate(sides)]
        for a,b in zip(pts,pts[1:]):rule(*a,*b,col,1.3 if sy else 1.65,sy)
        for x,y in pts:dot(x,y,col,sy,3.35 if sy else 2.25)
        rule(xx-20,yy+2.6,xx-3,yy+2.6,col,1.35,sy)
        dot(xx-12,yy+2.6,col,sy)
        text(xx,yy,label,7.9,col,bold=True)
    c.save()
def schema():
    make("address",490,125)
    text(2,114,"A   Select one position early",10,ink,bold=True)
    text(260,114,"B   Add values along a fixed address path",10,ink,bold=True)
    rule(248,1,248,122)
    for x,y,w,h,s,co in [(3,72,46,19,"h(t - 1)",blue),(62,72,57,19,"Top 32",blue),(132,72,105,19,"Fetch 32 rows",blue),
            (3,29,46,19,"h(t)",green),(132,29,105,19,"Attend and gate",green)]:
        rect(x,y,w,h,"#E8F2FA" if co==blue else "#E1F3EE")
        text(x+w/2,y+6,s,9,co,"center",True)
    arrow(50,81.5,60,81.5);arrow(120,81.5,130,81.5);arrow(50,38.5,130,38.5)
    arrow(184,71,184,50)
    text(90,57,"selection scores",7.5,gray,"center")
    rule(90,71,90,67,gray,.85);rule(90,54,90,39,gray,.85)
    text(3,5,"The current state can reweight rows but cannot replace them.",8,gray)
    text(260,95,"Example for leaf (13, 6) in a 16 × 16 table",8.6,gray)
    for x,n,i,j in [(261,1,0,0),(344,8,6,3),(428,16,13,6)]:
        h=50/n
        rect(x,29,50,50,"#F3F7F9")
        if n==16:rect(x+6*h,29+2*h,2*h,2*h,"#A8D5DF")
        for k in range(n+1):
            rule(x+k*h,29,x+k*h,79,"#B6C9D3",.38)
            rule(x,29+k*h,x+50,29+k*h,"#B6C9D3",.38)
        rect(x+j*h,29+(n-i-1)*h,h,h,blue)
        text(x+25,14,["Global","Parent (6, 3)","Leaf (13, 6)"][[1,8,16].index(n)],8.1,ink,"center",True)
    for x in [327,411]:text(x,49,"+",13,gray,"center",True)
    c.save()
def forest():
    make("steps",234,125)
    with (ROOT/"contrasts.csv").open() as f:
        r={x['comparison']:x for x in csv.DictReader(f)}
    X=lambda x:135+x*53
    text(3,114,"NLL reduction per expansion (millinats/token)",8.5,ink,bold=True)
    for v in [-1,0,1]:
        rule(X(v),20,X(v),104,gray if v==0 else line,.7)
        text(X(v),9,f"{v:+d}" if v else "0",8,gray,"center")
    for i,n in enumerate(sides[1:]):
        y=96-17*i
        text(3,y-2.7,f"{n//2}² to {n}²",7.8,ink)
        for p,dy,col in [("flat",-3,red),("hier",3,blue)]:
            z=r[f"adjacent strict {p} {n}"]
            rule(X(float(z["lower_95"])),y+dy,X(float(z["upper_95"])),y+dy,col,1.15)
            dot(X(float(z["mnat"])),y+dy,col,p=="flat",2.4)
    text(4,9,"Flat",7.8,red,bold=True);text(24,9,"Hier.",7.8,blue,bold=True)
    c.save()
if __name__=="__main__":
    graph()
    schema()
    forest()

