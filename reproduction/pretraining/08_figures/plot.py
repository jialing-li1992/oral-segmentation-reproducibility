"""从配对自助法汇总值绘制两幅补充图。"""
import argparse,csv,math
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
INK='#172F40';SUB='#425B6A';RULE='#8B9FAC';GRID='#D9E3E8';LIGHT='#EAF1F5'
BLUE='#006EA6';ORANGE='#B94C0B';GREEN='#08765B'
LABELS={'DEEPLABV3PLUS':'DeepLabV3+','SEGFORMER':'SegFormer MiT-B0'}
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','font.size':8.5,'text.color':INK,'axes.edgecolor':RULE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def plot(src,out):
    data=[z for z in read(src) if z['checkpoint']=='best' and z['seed']=='pooled' and z['metric']=='dice']
    val={(z['architecture'],z['target'],z['contrast']):z for z in data}
    models=[m for m in LABELS if any(k[0]==m for k in val)]
    assert models and len(val)==len(data)==18*len(models)
    out.mkdir(parents=True,exist_ok=True);trace=[]
    for fig in (3,4):
        groups=[]
        for tgt in ('SMART-OM','OralTriD'):
            lab='SMART-OM   (16 patients, 26 photographs)' if tgt=='SMART-OM' else 'OralTriD   (160 unique photographs)'
            groups.append((lab,[]))
            for m in models:
                specs=[('Within','A','C'),('Transfer','B','D')] if fig==3 else [('Transfer gap','gap_scratch','gap_pretrained'),('Interaction','interaction')]
                for spec in specs:
                    for j,k in enumerate(spec[1:]):
                        z=val[m,tgt,k];est,lo,hi=[float(z[x]) for x in ('estimate','lo95','hi95')]
                        assert lo<=est<=hi
                        groups[-1][1].append((LABELS[m] if j==0 and spec==specs[0] else '',spec[0] if j==0 else '',est,lo,hi,2 if k=='interaction' else j))
                        trace.append(dict(figure=f'S{fig}',architecture=m,target=tgt,contrast=k,estimate=est,lo95=lo,hi95=hi))
        W=475.2;step=18 if fig==3 else 19;h=step*sum(len(x[1]) for x in groups)+2*30;H=h+108
        f=plt.figure(figsize=(W/72,H/72),facecolor='white')
        def txt(x,y,text,bold=False,size=8.45,ha='left',c=INK):
            return f.text(x/W,1-y/H,text,fontsize=size,weight='bold' if bold else 'normal',ha=ha,va='center',color=c)
        keys=[('Scratch',BLUE,'o'),('ImageNet',ORANGE,'s')]+([('Interaction',GREEN,'D')] if fig==4 else [])
        f.legend([Line2D([],[],color=c,marker=mark,markersize=4.5,lw=1.35) for label,c,mark in keys],[s[0] for s in keys],loc='upper center',bbox_to_anchor=(.5,1-.5/H),frameon=False,ncol=len(keys),handlelength=2.0,columnspacing=2.6,fontsize=9)
        x0,x1=162,344
        txt(4,33,'Model',True);txt(93,33,'Comparison',True);txt((x0+x1)/2,33,'Dice (%)' if fig==3 else 'Dice difference (pp)',True,ha='center')
        txt(373,33,'Estimate',True,8.2,'center');txt(431,33,'95% CI',True,8.45,'center')
        ax=f.add_axes([x0/W,(H-43-h)/H,(x1-x0)/W,h/H])
        ax.set_ylim(h,0);ax.set_yticks([])
        rows=[r for _,items in groups for r in items]
        if fig==3:lo,hi=0,100;xs=np.arange(0,101,20)
        else:
            vals=[v for r in rows for v in r[3:5]]+[0.]
            xs=MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]).tick_values(min(vals)-3,max(vals)+3)
            lo,hi=xs[0],xs[-1]
        ax.set_xticks(xs);ax.set_xlim(lo,hi);ax.tick_params(axis='x',length=3,pad=3,labelsize=8)
        v=0
        for label,items in groups:
            f.add_artist(Rectangle((0,1-(43+v+21)/H),1,20/H,transform=f.transFigure,facecolor=LIGHT,edgecolor='none',zorder=2))
            txt(5,43+v+11,label,True,8.8)
            v+=25
            ax.vlines(xs,v,v+len(items)*step,color=GRID,lw=.62)
            ax.vlines(0,v,v+len(items)*step,color=SUB,lw=1.03)
            for j,(m,comp,est,l,u,k) in enumerate(items):
                y=v+step/2
                if j and m:
                    f.add_artist(Line2D([.01,.99],[1-(v+43)/H]*2,color=GRID,lw=.6,transform=f.transFigure))
                txt(4,y+43,m,False,8.25);txt(93,y+43,comp,k==2,8.1,c=GREEN if k==2 else SUB)
                _,color,marker=keys[k]
                ax.errorbar(est,y,xerr=[[est-l],[u-est]],color=color,fmt=marker,ms=(3.2 if fig==3 else 4.3),markeredgewidth=.65,elinewidth=1.42,capsize=2.7,capthick=.95)
                def fmt(x):return (f'{x:.2f}' if fig==3 else f'{x:+.2f}').replace('-','−')
                txt(391,y+43,fmt(est),k==2,8.1,'right')
                txt(433,y+43,'['+fmt(l)+', '+fmt(u)+']',False,7.8,'center')
                v+=step
            v+=5
        ax.set_xlabel('Foreground Dice (%)' if fig==3 else 'Difference (percentage points)',fontsize=8.4,labelpad=3)
        txt(4,H-14,'Within and transfer estimates share the same target cases.' if fig==3 else 'Interaction = ImageNet gap − scratch gap. Each gap is transfer minus within-dataset Dice.',size=8.1,c=SUB)
        f.canvas.draw();renderer=f.canvas.get_renderer()
        for t in f.texts:
            box=t.get_window_extent(renderer=renderer)
            assert box.x0>=0 and box.x1<=f.bbox.width+1,(t.get_text(),box)
        for ext in ['pdf','png']:f.savefig(out/f'FIGURE_S{fig}.{ext}',dpi=600,facecolor='white')
        plt.close(f)
    with (out/'FIGURE_DATA.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=trace[0]);w.writeheader();w.writerows(trace)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'06_statistics/PRETRAINING_BOOTSTRAP_RESULTS.csv');p.add_argument('--out',type=Path,default=ROOT/'08_figures')
    a=p.parse_args();plot(a.input,a.out)
