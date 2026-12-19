"""Fig. 1 of the paper (pipeline overview), drawn as a vector PDF at 7.2 in and placed at the
12.5 cm text width; the smallest text is 10.4 pt before scaling (about 7 pt in print).
Inputs: paper_figures/arch_inputs (frames, subbands, descriptor and kernel images of one Kitchen
test demonstration). Font: TeX Gyre Termes."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib import font_manager as fm
import numpy as np
from PIL import Image
for f in ['regular','bold','italic','bolditalic']:
    fm.fontManager.addfont(f'/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-{f}.otf')
mpl.rcParams.update({'font.family':'TeX Gyre Termes','mathtext.fontset':'stix','font.size':10,'pdf.fonttype':42})
W,H=100,44.6
fig=plt.figure(figsize=(7.2,7.2*H/W)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
INK='#222222'; GREY='#5f5f5f'; ACC='#2E5C9A'; RED='#B03A2E'; GRN='#3B8B4E'
def panel(x0,y0,x1,y1,fc,ec,lw=1.0,ls='-',r=1.2,z=1):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,ls=ls,zorder=z))
def img(name,x0,y0,w,h,z=3,border=True,keyw=False):
    a=np.asarray(Image.open(name).convert('RGBA')).copy()
    if keyw:
        m=(a[...,:3].astype(int).sum(-1)>735); a[m,3]=0
    ax.imshow(a,extent=(x0,x0+w,y0,y0+h),zorder=z,interpolation='lanczos')
    if border: ax.add_patch(Rectangle((x0,y0),w,h,fill=False,ec='#555555',lw=0.5,zorder=z+1))
def badge(x,y,n,r=1.0):
    return
    ax.add_patch(Circle((x,y),r,fc=ACC,ec='white',lw=0.6,zorder=9))
    ax.text(x,y-0.05,str(n),color='white',ha='center',va='center',fontsize=7.5,fontweight='bold',zorder=10)
def arrow(p,q,color=INK,ls='-',lw=1.0,ms=8,z=5):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=ms,color=color,lw=lw,ls=ls,zorder=z,shrinkA=0,shrinkB=0))
FS=1.1
def t(x,y,s,**k):
    if 'fontsize' in k: k['fontsize']=max(k['fontsize']*FS,10.4)
    k.setdefault('ha','center'); k.setdefault('va','center'); k.setdefault('color',INK); k.setdefault('zorder',7)
    ax.text(x,y,s,**k)
def block(x0,x1,yc,l1,l2,ours=False,n=None,note=None,h=None):
    if h is None: h=9.6 if note else 7.0
    y0=yc-h/2
    panel(x0,y0,x1,y0+h,'#DCE7F7','#6A8CC0',lw=1.0,r=0.8,z=4)
    if note:
        t((x0+x1)/2,yc+2.8,l1,fontsize=9.8); t((x0+x1)/2,yc,l2,fontsize=8.4,color=GREY)
        t((x0+x1)/2,yc-2.8,note,fontsize=8.4,color=GREY)
    else:
        t((x0+x1)/2,yc+1.3,l1,fontsize=9.8); t((x0+x1)/2,yc-1.4,l2,fontsize=8.4,color=GREY)
    if n: badge(x0+0.2,y0+h-0.2,n)

import json
import pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
IN=ROOT/'paper_figures'/'arch_inputs'
KM=json.load(open(IN/'meta.json')); NN=KM['N']; cuts=[0]+KM['cuts']+[NN]; NS=len(cuts)-1
# ===== Panel A =====
A0,A1=25.2,43.8
panel(0.4,A0,99.6,A1,'#EEEAF7','#8C7BB8',lw=1.1)
t(1.4,A1-1.8,'A. Training-free segmentation front end',ha='left',fontsize=11)
yc=33.0; S=6.6; iy=yc-S/2
img(str(IN/'frames.png'),0.8,iy-0.1,6.8,6.8,border=False,keyw=True); t(4.6,iy-1.9,r'frames $x_t$',fontsize=8.8,color=GREY)
x=7.7
def nxt(w):
    global x
    arrow((x,yc),(x+1.0,yc)); x0=x+1.0; x=x0+w; return x0
b=nxt(10.6); block(b,b+10.6,yc,'2D-DWT','db4, 4 levels')
b=nxt(S); img(str(IN/'dwt.png'),b,iy,S,S); t(b+S/2,iy-1.9,'13 subbands',fontsize=8.8,color=GREY)
b=nxt(16.4); block(b,b+16.4,yc,'Wavelet descriptor','6 stats per subband',ours=True,n=1,note='501-D, no training')
b=nxt(3.0); img(str(IN/'desc.png'),b,iy,3.0,S); t(b+1.5,iy-1.9,r'$\phi_t\in\mathbb{R}^{501}$',fontsize=8.8,color=GREY)
b=nxt(10.6); block(b,b+10.6,yc,'RBF kernel',r'z-score, $\gamma$')
b=nxt(S); img(str(IN/'kernel.png'),b,iy,S,S); t(b+S/2,iy-1.9,r'kernel $K$',fontsize=8.8,color=GREY)
x0k=x+1.0; b=x0k; x=b+19.6
# stacked: white KTS DP (top) -> blue penalty selection (bottom)
bw_=19.6; hb=5.6
panel(b,yc+0.6,b+bw_,yc+0.6+hb,'#DCE7F7','#6A8CC0',lw=1.0,r=0.8,z=4)
t(b+bw_/2,yc+0.6+hb/2+1.2,'KTS dynamic program',fontsize=9.0)
t(b+bw_/2,yc+0.6+hb/2-1.3,r'cuts for each $m$',fontsize=8.0,color=GREY)
arrow((b+bw_/2,yc+0.6),(b+bw_/2,yc-0.6),ms=6)
panel(b,yc-0.6-hb,b+bw_,yc-0.6,'#DCE7F7','#6A8CC0',lw=1.0,r=0.8,z=4)
t(b+bw_/2,yc-0.6-hb/2+1.2,r'Penalty selects $m^{*}$',fontsize=9.2)
t(b+bw_/2,yc-0.6-hb/2-1.3,r'$L(m)+\lambda\, m\log N$',fontsize=8.0,color=GREY)
badge(b+0.2,yc-0.8,2)
KTSX=b+bw_/2
arrow((b-1.0,yc),(b,yc+0.6+hb/2),ms=6)
PEN_OUT=(b+bw_,yc-0.6-hb/2)
kx=x+1.0; x=kx+S; b=kx
arrow(PEN_OUT,(kx,yc),ms=6)
img(str(IN/'kernel.png'),kx,iy,S,S); u=S/NN
for a,bb in zip(cuts[:-1],cuts[1:]):
    ax.add_patch(Rectangle((kx+a*u,iy+S-bb*u),(bb-a)*u,(bb-a)*u,fill=False,ec=RED,lw=0.9,zorder=5))
t(kx+S/2,iy-1.9,r'$m^{*}=4$',fontsize=8.8,color=GREY)
SEGX=kx+S/2
print('row A ends at',x)
# ===== Panel B (right-to-left) =====
B0,B1=4.6,21.4
panel(0.4,B0,99.6,B1,'#FBF2D8','#C9A646',lw=1.1)
t(1.4,B1-1.8,'B. Phase-indexed reward learning',ha='left',fontsize=11)
yb=11.6
# segments (right)
sx0,sx1=71.0,98.8; sy=15.6
pal=['#C9D3E3','#9DB0CC']
for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
    xa=sx0+(sx1-sx0)*a/NN; xb=sx0+(sx1-sx0)*b/NN
    ax.add_patch(Rectangle((xa,sy),xb-xa-0.2,1.4,fc=pal[i%2],ec='none',zorder=4))
    t((xa+xb)/2,sy+0.7,f'{i+1}',fontsize=6.4,color='#1d2f4f')
n=NS; gap=0.35; th=6.6; tw=th*158/182; ty=sy-1.0-th
sx_img0=(sx0+sx1)/2-(n*tw+(n-1)*gap)/2
for i in range(n):
    x=sx_img0+i*(tw+gap); img(str(IN/f'f{i}.png'),x,ty,tw,th,border=False)
t((sx0+sx1)/2,ty-1.8,r'segments, phase label $q_t$',fontsize=8.8,color=GREY)
# arrow from A's segmented kernel down to segments
arrow((SEGX,iy-3.1),(SEGX,sy+1.5))
arrow((sx0-0.2,yb),(69.4,yb))
block(53.0,69.4,yb,'Phase indexing',r'$\Psi_t=e_{q_t}\otimes f_t$',ours=True,n=3,note='per-phase weights')
arrow((53.0,yb),(51.6,yb))
# Psi_t vector
vx0=39.4; cw=2.6; cg=0.3; cy=yb+0.4
cols=plt.cm.tab10(np.arange(8))
for k in range(NS):
    x=vx0+k*(cw+cg); act=(k==1)
    ax.add_patch(Rectangle((x,cy),cw,2.2,fc=(cols[2] if act else 'white'),alpha=(0.6 if act else 1),ec='#7a7a7a',lw=0.6,zorder=4))
t(vx0+1.5*(cw+cg)-cg/2,cy+3.2,r'$q_t$',fontsize=7.6,color=GREY)
t(vx0+NS/2*(cw+cg)-cg/2,cy-1.7,r'$\Psi_t$: only $q_t$ active',fontsize=8.8,color=GREY)
t(vx0+NS/2*(cw+cg)-cg/2,cy-4.0,r'$\Delta_k$ kept per phase',fontsize=8.8,color=GREY)
arrow((vx0-0.2,yb),(37.6,yb))
block(20.4,37.6,yb,'Max-margin IRL',r'policy bank')
arrow((20.4,yb),(19.2,yb))
# W blocks
wx0=1.2; ww=4.1; wg=0.3; wy=yb+0.4
for k in range(NS):
    x=wx0+k*(ww+wg)
    ax.add_patch(Rectangle((x,wy),ww,2.2,fc=cols[k],alpha=0.3,ec=cols[k],lw=0.7,zorder=4))
    t(x+ww/2,wy+1.1,f'$w_{k+1}$',fontsize=8.4)
t(wx0+NS/2*(ww+wg)-wg/2,wy-2.0,r'$r_W(t)=w_{q_t}^{\top}f_t$',fontsize=9.4)
# ===== legend =====
panel(0.4,0.2,99.6,3.6,'#F7F7F7','#9A9A9A',lw=0.8,r=0.7)
ly=1.9
arrow((1.8,ly),(5.4,ly)); t(6.0,ly,'Data flow',ha='left',fontsize=8.8)
panel(20.0,ly-0.9,23.2,ly+0.9,'#DCE7F7','#6A8CC0',lw=1.0,r=0.3,z=4); t(23.8,ly,'Operation',ha='left',fontsize=8.8)
ax.add_patch(Rectangle((44.0,ly-0.8),1.6,1.6,fc=cols[2],alpha=0.6,ec='#7a7a7a',lw=0.6)); t(46.2,ly,'Active phase block',ha='left',fontsize=8.8)
ax.add_patch(Rectangle((70.0,ly-0.8),2.2,1.6,fill=False,ec=RED,lw=0.9)); t(72.8,ly,'Selected segment',ha='left',fontsize=8.8)
fig.savefig(ROOT/'paper_figures'/'fig_architecture.pdf')
print('ok')
