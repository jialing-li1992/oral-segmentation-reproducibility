"""按 V2 留档汇总重排图件。在本阶段生成矢量图和 Word 内嵌位图。"""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
import argparse
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = HERE.parent
AUDIT = HERE / "data"
MODELS = ("U-Net", "Attention U-Net", "DeepLabV3+", "SegNet", "SegFormer MiT-B0")
PROTOCOLS = ("A-I", "A-P", "B-R", "B-G", "B-D")
STEPS = np.arange(100, 6001, 100)
INK = "#172F40"
SUB = "#425B6A"
RULE = "#8B9FAC"
GRID = "#D9E3E8"
LIGHT = "#EAF1F5"
BLUE = "#006EA6"
GREEN = "#08765B"
ORANGE = "#B94C0B"
PURPLE = "#835180"
SLATE = "#3D5267"
COLORS = [BLUE, GREEN, ORANGE, PURPLE, SLATE]
W = 6.6 * 72
records = {}
sources = {}
mpl.rcParams.update({
    "pdf.fonttype":42, "ps.fonttype":42, "font.family":"DejaVu Sans", "font.size":9,
    "hatch.linewidth":.65, "text.color":INK, "axes.edgecolor":RULE, "axes.labelcolor":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.linewidth":.7,"axes.spines.top":False,
    "axes.spines.right":False, "xtick.labelsize":8.4,"ytick.labelsize":8.4,
    "axes.labelsize":9, "axes.axisbelow":True, "legend.frameon":False, "savefig.bbox":None,
    "figure.facecolor":"white", "axes.facecolor":"white", "axes.unicode_minus":True,
    "lines.solid_capstyle":"round","axes.grid":False,
})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(path):
    raw = (SUPPLEMENT / path).read_bytes() if path!="controlled/R3_validation.csv" else (AUDIT/"validation.csv").read_bytes()
    sources[path] = sha(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def canvas(height):
    fig = plt.figure(figsize=(6.60, height), dpi=120)
    fig.H = height * 72
    return fig


def axes(f, x, y, width, height):
    ax = f.add_axes([x/W, 1-(y+height)/f.H, width/W, height/f.H])
    ax.tick_params(length=2.5, color=RULE, pad=3)
    return ax


def txt(f, x, y, s, size=9, bold=False, align="left", color=INK, **options):
    return f.text(x/W, 1-y/f.H, s, va="center", ha=align, fontsize=size, color=color,
                  weight="bold" if bold else "normal", **options)


def line(f, x0, y, x1, color=GRID, lw=.6):
    f.add_artist(Line2D([x0/W,x1/W],[1-y/f.H]*2, transform=f.transFigure, lw=lw, color=color))


def panel(f, x, y, letter, title, fontsize=10):
    txt(f,x,y,letter,11,True,color=BLUE)
    txt(f,x+15,y,title,fontsize,True)


def strip(f, y, h=16, left=10):
    f.add_artist(Rectangle((left/W,1-(y+h/2)/f.H), (W-left-10)/W, h/f.H, linewidth=0,
                           transform=f.transFigure, facecolor=LIGHT, zorder=1.5))


def ticks(ax, xs, labels=None):
    ax.set_xticks(xs, labels)
    ax.tick_params(axis="x", length=2.7, color=RULE, pad=3.0, labelbottom=True)


def updates(ax):
    ax.set_xlim(0, 6100)
    ticks(ax,[0,2000,4000,6000],["0","2,000","4,000","6,000"])
    ax.tick_params(axis="x", labelsize=8.1, pad=2.4, length=2)
    ax.grid(axis="x", color="#E4EBEE", lw=.45)


def save(f,key,detail):
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    texts=[]
    for item in f.findobj(mpl.text.Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        bbox=item.get_window_extent(renderer)
        if not bbox.width or not bbox.height:
            continue
        texts.append((item.get_text(),bbox))
    margins=[min(b.x0,b.y0,f.bbox.width-b.x1,f.bbox.height-b.y1)*72/f.dpi for _,b in texts]
    collisions=[]
    for i,(a,b) in enumerate(texts):
        for c,d in texts[i+1:]:
            common=mpl.transforms.Bbox.intersection(b,d)
            if common and common.width*72/f.dpi>.75 and common.height*72/f.dpi>.75:
                collisions.append([a,c])
    records[key]={"width_in":6.6,"height_in":f.H/72,"min_text_margin_pt":round(min(margins),2),
                  "text_overlaps":collisions,"axes":len(f.axes),**detail}
    print(key,round(min(margins),2),collisions,flush=True)
    f.savefig(CHECK/f"draft_{key}.png",dpi=140)
    if "--draft" not in sys.argv:
        assert not collisions and min(margins)>4, key
        f.savefig(OUT/f"FIGURE_{key}.pdf",metadata={"CreationDate":None,"ModDate":None},dpi=600)
        f.savefig(OUT/f"FIGURE_{key}.png",dpi=600,metadata={"Title":"Historical dataset eligibility and evaluation units"} if key=="A" else None)
    plt.close(f)


def figure_b():
    r={(x["protocol"],x["split_seed"]):x for x in table("TableS4_C1_PatientOverlap.csv")}
    ai,ap=r["A-I","11"],r["A-P","11"]
    both=int(ai["shared_test_patient_N_AI_AP"])
    counts=[int(ai["test_patient_N"])-both,both,int(ap["test_patient_N"])-both]
    assert sum(counts)==int(ai["union_test_patient_N_AI_AP"])
    f=canvas(5.12)
    panel(f,11,13,"A","Test cohort membership in split 11")
    ax=axes(f,15,28,W-30,45)
    ax.set_xlim(0,sum(counts))
    ax.set_ylim(0,1)
    ax.axis("off")
    left=0
    for n,lab,col in zip(counts,["A-I only","Shared","A-P only"],[BLUE,PURPLE,GREEN]):
        ax.barh(.5,n,left=left,height=1,color=col,edgecolor="white",linewidth=1)
        ax.text(left+n/2,.5,f"{lab}\n{n} patients",color="white",fontsize=8.8,weight="bold",ha="center",va="center",linespacing=1.3)
        left+=n
    for x,proto,row,a in [(15,"A-I",ai,"left"),(W-15,"A-P",ap,"right")]:
        values=" / ".join(row[k] for k in ("train_record_N","validation_record_N","test_record_image_N"))
        txt(f,x,86,f"{proto}   {values}",8.6,True,a)
    txt(f,W/2,86,"Training / validation / test records",8.5,align="center",color=SUB)
    line(f,11,102,W-11)
    panel(f,11,119,"B","A-I test patients also seen during development")
    bottom=axes(f,52,156,W-70,129)
    seeds=["11","23","37"]
    groups=[r["A-I",s] for s in seeds]
    for offset,k,name,color,hatch in [(-.16,"train_test_patient_overlap_N","Training and test",BLUE,""),
                                        (.16,"validation_test_patient_overlap_N","Validation and test",ORANGE,"///")]:
        bars=bottom.bar(np.arange(3)+offset,[int(g[k]) for g in groups],width=.265,
                        label=name,edgecolor="white",color=color,hatch=hatch,linewidth=.5)
        bottom.bar_label(bars,labels=[g[k]+"/"+g["test_patient_N"] for g in groups],fontsize=8.5,padding=3)
    bottom.set(xlim=(-.5,2.5),ylim=(0,50),ylabel="Shared patients (n)",xlabel="Split seed")
    ticks(bottom,range(3),seeds)
    bottom.set_yticks(range(0,51,10))
    bottom.grid(axis="y",lw=.55,color=GRID)
    bottom.legend(loc="center",bbox_to_anchor=(.5,1-140/f.H),bbox_transform=f.transFigure,
                  ncol=2,fontsize=8.8,handlelength=1.55)
    line(f,11,329,W-11)
    txt(f,13,342,"A-P had no patient overlap between partitions.",8.6,color=SUB)
    txt(f,13,355,"In A-I split 23, one photograph appeared in both training and test sets.",8.6,color=SUB)
    save(f,"B",{"split_seed_labels":seeds,"split11_union":sum(counts)})


def figure_c():
    path=AUDIT/"scope.csv"
    audit=AUDIT/"masks.json"
    for s in (path,audit):
        sources[str(s.relative_to(ROOT))]=sha(s.read_bytes())
    scope=list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
    choices=json.loads(audit.read_text())
    matches={(x["scoring_scope"],str(x["split_seed"])):x["same_mask_pixels"] for x in choices}
    assert [matches["CANONICAL",i] for i in ["23","37"]]==[4,4]
    f=canvas(5.10)
    panel(f,11,13,"A","B-R test images also seen during development")
    styles=[(BLUE,"","Training, same reference"),(GREEN,"///","Training, different reference"),(ORANGE,"..","Validation only")]
    chart=axes(f,76,53,W-99,128)
    chart.set(ylim=(2.48,-.48),xlim=(0,16.35))
    chart.grid(axis="x",color=GRID,lw=.62)
    ticks(chart,np.arange(0,17,2))
    chart.set_xlabel("Number of exposed test image identities",labelpad=5)
    chart.set_yticks(range(3),[f"Split {r['split_seed']}\nn = {r['test_n']}" for r in scope])
    chart.tick_params(axis="y",length=0,pad=7)
    totals=[]
    for i,row in enumerate(scope):
        same=matches["EXECUTED",row["split_seed"]]
        widths=(same,int(row["train_test"])-same,int(row["validation_test_only"]))
        start=0
        for width,(color,hatch,_) in zip(widths,styles):
            if width:
                chart.barh(i,width,height=.6,left=start,color=color,edgecolor="white",hatch=hatch)
                chart.text(start+width/2,i,str(width),ha="center",va="center",fontsize=9.2,color="white",
                           weight="bold",bbox=dict(boxstyle="square,pad=.1",fc=color,ec="none"))
                start+=width
        totals.append(start)
    f.legend(handles=[Patch(facecolor=c,hatch=h,ec="white",label=l) for c,h,l in styles],
             loc="center",bbox_to_anchor=(.5,1-35/f.H),ncol=3,columnspacing=1.1,
             handlelength=1.4,handletextpad=.5,fontsize=8.45)
    line(f,11,224,W-11)
    panel(f,11,241,"B","Reference masks and checkpoint selection")
    for i,(sub,info) in enumerate([
        ("Canonical rescoring","In splits 23 and 37, four exposed training masks per split\nmatched the canonical test mask."),
        ("Validation exposure","Across splits, 11 test identities also appeared in validation only.\nOmitting them changed 1 of 19 selected checkpoints."),
        ("Image grouping","B-G and B-D shared no exact test photos with development.\nPatient linkage was unavailable.")]):
        y=268+i*36
        txt(f,13,y,sub,8.9,True)
        txt(f,142,y,info,8.45,linespacing=1.32)
        if i<2: line(f,13,y+18,W-13)
    assert totals==[16,12,14]
    save(f,"C",{"exposed_counts":totals,"split_order":[11,23,37]})


def figure_d():
    data={}
    for filename in ("TableS2_C1_Effects_S2.csv","TableS7_C2_Effects.csv","TableS12_C3_TargetEffects.csv"):
        for r in table(filename):
            if r["metric"]=="Dice":
                data[r["contrast"],r["model"]]=[float(r[k]) for k in
                        ("effect_percentage_points","ci_low_percentage_points","ci_high_percentage_points")]
    archived=AUDIT/"mask_contrasts.csv"
    sources[str(archived.relative_to(ROOT))]=sha(archived.read_bytes())
    original=list(csv.DictReader(io.StringIO(archived.read_text(encoding="utf-8-sig"))))
    # 旧汇总还包含 10 行同源不同目标的次要比较，图 D 只收录同一目标下的迁移差。
    original=[r for r in original if r["contrast"].startswith("DELTA_")]
    assert len(data)==len(original)==30
    for r in original:
        old=[100*float(r[k]) for k in ("effect_raw","ci_low","ci_high")]
        np.testing.assert_allclose(data[r["contrast"],r["model"]],old,rtol=0,atol=1e-9)
    f=canvas(7.20)
    settings=[("DELTA_C1","C1","A-P − A-I"),("DELTA_B1","C2 primary","B-G − B-R"),
              ("DELTA_B2","C2 primary","B-D − B-G"),("DELTA_Btotal","C2 secondary","B-D − B-R"),
              ("DELTA_C3_SMART","C3   SMART-OM target","Transfer − within dataset"),
              ("DELTA_C3_ORAL","C3   OralTriD target","Transfer − within dataset")]
    scales=[((-10,15),[-10,-5,0,5,10,15]),((-6.5,6.5),[-6,-3,0,3,6]),
            ((-75,3),[-75,-60,-45,-30,-15,0])]
    for i,(contr,title,sub) in enumerate(settings):
        row,col=divmod(i,2)
        x=117+186*col
        y=13+158*row
        panel(f,x-4,y,chr(65+i),title,9.5)
        txt(f,x-4,y+14,sub,8.5,color=SUB)
        ax=axes(f,x,y+25,149,91)
        bounds,locations=scales[0 if i==0 else 1 if i<4 else 2]
        ax.set(xlim=bounds,ylim=(4.58,-.58))
        ticks(ax,locations)
        ax.set_yticks(range(5), MODELS if not col else [""]*5)
        ax.tick_params(axis="y",length=0,pad=6,labelsize=8.35)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y",lw=.55,color=GRID)
        ax.axvline(0,lw=.95,color=SUB,ls=(0,(3,2)))
        ax.set_xlabel("Dice difference (pp)",labelpad=2.8,fontsize=8.5)
        for pos,(model,marker,c) in enumerate(zip(MODELS,["o","s","D","^","P"],[BLUE,GREEN,PURPLE,ORANGE,SLATE])):
            val,lo,hi=data[contr,model]
            assert bounds[0]<=lo<=val<=hi<=bounds[1]
            ax.errorbar(val,pos,xerr=[[val-lo],[hi-val]],fmt=marker,color=c,markersize=5.1,
                        elinewidth=1.45,capsize=2.6,capthick=1.05,zorder=4)
        if col and row<2:
            line(f,11,y+149,W-11)
    line(f,11,479,W-11)
    txt(f,12,491,"Points show Dice differences in percentage points (pp) with pointwise 95% intervals.",8.4,color=SUB)
    txt(f,12,505,"Panels B–D share the C2 scale. Panels E and F share the C3 scale. C1 has its own scale.",8.4,color=SUB)
    save(f,"D",{"estimates":len(data),"axis_families":scales,"checked_against_original_mask_summary":True})


def figure_e():
    curves=table("figures/FIGURE_E_VALIDATION_MEDIANS_AND_QUARTILES.csv")
    selected=table("figures/FIGURE_E_SELECTED_UPDATE_FREQUENCIES.csv")
    paths=defaultdict(list)
    marks=defaultdict(list)
    for r in curves:
        paths[r["architecture"],r["protocol"]].append((int(r["optimizer_update"]),float(r["median_record_macro_dice"])))
    for r in selected:
        marks[r["architecture"],r["protocol"]].extend([int(r["selected_optimizer_update"])]*int(r["fits_at_selected_update"]))
    assert len(curves)==1500 and sum(map(len,marks.values()))==95
    f=canvas(7.33)
    styles=dict(zip(PROTOCOLS,zip(COLORS,["-","--","-",(0,(4,1.7)),(0,(1.2,1.5))],["o","s","D","^","P"])))
    # 各列横向刻度一致，刻度文字不依赖其他面板。
    columns=[(51,109),(187,109),(339,115)]
    for i,lab in enumerate(("SMART-OM","OralTriD","Selected step")):
        panel(f,columns[i][0]-4,11,"ABC"[i],lab,9.45)
    f.legend(handles=[Line2D([],[],marker=m,ls=ls,color=c,label=k,ms=4,lw=1.3) for k,(c,ls,m) in styles.items()],
             ncol=5,loc="center",bbox_to_anchor=(.5,1-31/f.H),fontsize=8.8,columnspacing=1.9,handlelength=2)
    txt(f,10,268,"Validation Dice (%)",9,align="center",rotation=90)
    for i,model in enumerate(MODELS):
        y=51+i*91
        n=sum(len(marks[model,prot]) for prot in PROTOCOLS)
        strip(f,y,14,left=19)
        txt(f,26,y,model,9.1,True)
        txt(f,W-26,y,f"{n} fits",8.45,align="right",color=SUB)
        for j,(x,w) in enumerate(columns):
            ax=axes(f,x,y+12,w,51.5)
            updates(ax)
            ax.grid(axis="y",lw=.5,color=GRID)
            ax.tick_params(axis="y",length=0,pad=3,labelsize=7.9)
            if j<2:
                ax.set_ylim(0,80)
                ax.set_yticks([0,25,50,75])
                for k in (PROTOCOLS[:2] if j==0 else PROTOCOLS[2:]):
                    c,ls,_=styles[k]
                    steps,v=zip(*sorted(paths[model,k]))
                    np.testing.assert_array_equal(steps,STEPS)
                    assert min(v)>=0 and max(v)<=.8
                    ax.plot(steps,np.asarray(v)*100,ls=ls,color=c,lw=1.15)
            else:
                ax.set_ylim(4.56,-.56)
                ax.set_yticks(range(5),PROTOCOLS)
                ax.spines["left"].set_visible(False)
                for jj,k in enumerate(PROTOCOLS):
                    c,_,m=styles[k]
                    clusters=[]
                    for x0 in sorted(marks[model,k]):
                        assert x0 in STEPS
                        if not clusters or x0-clusters[-1][-1]>100:
                            clusters.append([])
                        clusters[-1].append(x0)
                    # 仅在纵向平移相邻符号，保持横向读数和每次选点不变。
                    for cluster in clusters:
                        assert len(cluster)<=3
                        for x0,lane in zip(cluster,{1:[0],2:[-.21,.21],3:[-.35,.35,0]}[len(cluster)],strict=True):
                            ax.plot(x0,jj+lane,marker=m,color=c,ms=2.85,mew=.25,ls="none",clip_on=False,zorder=4)
    for j,(x,w) in enumerate(columns):
        txt(f,x+w/2,502,"Optimizer updates" if j<2 else "Selected update",8.75,align="center")
    txt(f,W/2,517,"Each checkpoint symbol represents one fit. Stacked symbols preserve the selected update.",8.05,align="center",color=SUB)
    save(f,"E",{"median_values":len(curves),"selected_steps":sum(map(len,marks.values())),"x_ticks":[0,2000,4000,6000]})


def number(x, signed=False):
    return (f"{x:+.2f}" if signed else f"{x:.2f}").replace("-","−")


def forest(key):
    groups=defaultdict(list)
    for r in table("figures/FIGURES_F_G_DATA.csv"):
        if r["figure"]==key:
            groups[r["comparison"]].append(r)
    assert len(groups)==(5 if key=="F" else 6)
    f=canvas(6.00 if key=="F" else 6.90)
    # 交替分组标题跨越所有数据列。标签、数值和区间分别对齐，F、G 的原点位置一致。
    x0=116
    width=184
    txt(f,14,13,"Model",9.1,True)
    txt(f,x0+width/2,13,"Dice difference (pp)",9.1,True,"center")
    txt(f,350,13,"Estimate",8.75,True,"right")
    txt(f,410,13,"95% CI",8.75,True,"center")
    ax=axes(f,x0,33,width,len(groups)*64-2)
    ax.set_xlim(-10,20)
    ax.set_ylim(len(groups)*64-2,0)
    ticks(ax,range(-10,21,5))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Dice difference (percentage points)",labelpad=4.6,fontsize=8.7)
    for i,(label,items) in enumerate(groups.items()):
        assert [v["row"] for v in items]==[MODELS[0],MODELS[-1]]
        y=33+i*64
        strip(f,y,16)
        first,desc=label.split("    ",1)
        if key=="G" and first!="Controlled":
            first,desc="Historical",first+"    "+desc.replace("Historical, ","")
        txt(f,14,y,first,8.9,True)
        txt(f,79 if key=="G" else 54,y,desc,8.8,True)
        ax.vlines(np.arange(-10,21,5),i*64+8.5,i*64+55.5,color=GRID,lw=.55)
        ax.vlines(0,i*64+8.5,i*64+55.5,color=SUB,lw=1.05)
        for j,r in enumerate(items):
            c,mark=[(BLUE,"o"),(ORANGE,"s")][j]
            a,l,h=[float(r[k]) for k in ("estimate_pp","lower95_pp","upper95_pp")]
            assert -10<l<=a<=h<20
            ty=y+21+j*21
            txt(f,14,ty,r["row"],8.65)
            ax.errorbar(a,ty-33,xerr=[[a-l],[h-a]],fmt=mark,ms=5,color=c,lw=1.5,capsize=3,capthick=1.05)
            txt(f,350,ty,number(a,True),8.9,True,"right")
            txt(f,410,ty,f"[{number(l)}, {number(h)}]",8.8,align="center")
    line(f,11,f.H-37,W-11)
    txt(f,13,f.H-24,"Intervals are pointwise. The vertical line marks no difference.",8.45,color=SUB)
    note=("Positive values favor exposure or higher sampling weight." if key=="F"
          else "Positive values favor the first condition in each comparison.")
    txt(f,13,f.H-11,note,8.45,color=SUB)
    save(f,key,{"estimates":2*len(groups),"x_limits":[-10,20],"x_step":5,"zero_pt":x0+width/3})


def figure_s1():
    runs=defaultdict(list)
    for r in table("controlled/R3_validation.csv"):
        runs[r["experiment"],r["model"],r["arm"],r["seed"]].append((int(r["update"]),float(r["validation_dice"]),int(r["selected"])))
    assert len(runs)==30 and all(len(v)==60 for v in runs.values())
    f=canvas(6.69)
    styles=[(BLUE,"-","o","Control"),(ORANGE,"--","s","Exposure or weighting")]
    f.legend(handles=[Line2D([],[],marker=m,mfc="white",ls=ls,color=c,label=t,lw=1.4,ms=5) for c,ls,m,t in styles],
             loc="center",bbox_to_anchor=(.5,1-14/f.H),ncol=2,fontsize=9)
    for i,exp in enumerate(["C1","C2-A","C2-B"]):
        for j,model in enumerate([MODELS[0],MODELS[-1]]):
            x=49+j*222
            y=38+i*144
            txt(f,x-1,y,exp,9.5,True,color=BLUE)
            txt(f,x+33,y,model,9.5,True)
            ax=axes(f,x,y+12,182,89)
            updates(ax)
            ax.set_xlabel("Optimizer updates",fontsize=8.55,labelpad=3.2)
            ax.set_yticks([0,25,50,75])
            ax.set_ylim(0,78)
            if j==0:
                ax.set_ylabel("Validation Dice (%)",fontsize=8.8)
            ax.grid(axis="y",lw=.6,color=GRID)
            for arm,(c,ls,mark,_) in zip(("control","exposed"),styles):
                src="C2-A" if arm=="control" and exp=="C2-B" else exp
                values=[]
                for seed in ["101","202","303"]:
                    steps,dice,sel=zip(*sorted(runs[src,model,arm,seed]))
                    np.testing.assert_array_equal(steps,STEPS)
                    idx=np.argmax(dice)
                    assert sum(sel)==1 and sel[idx]==1 and 0<=min(dice)<=max(dice)<.78
                    values.append(np.asarray(dice)*100)
                    ax.plot(steps[idx],dice[idx]*100,marker=mark,ls="none",mfc="white",ms=4.1,mec=c,mew=1,zorder=5)
                ax.plot(STEPS,np.median(values,axis=0),color=c,ls=ls,lw=1.2)
    line(f,11,457,W-11)
    txt(f,W/2,470,"Lines show medians across three seeds. Open symbols mark the selected checkpoints.",8.25,align="center",color=SUB)
    save(f,"S1",{"distinct_fits":len(runs),"validation_measurements":sum(map(len,runs.values())),"x_ticks":[0,2000,4000,6000]})


def figure_a():
    # 复用历史图 A 的程序、图幅、配色和布局，只读取原队列审计的非敏感汇总。
    path=AUDIT/"eligibility.json"
    sources[path.name]=sha(path.read_bytes())
    q=json.loads(path.read_text())
    smart=dict(q["smart"],paired=q["paired"],c1=q["eligible"])
    oral=dict(raw=q["oral"],core=q["core"])
    smart_target=q["smart_target"]
    oral_target={"unique_images":q["oral_target"]}
    WIDTH=6.60
    INK = "#142532"
    MEDIUM = "#455662"
    GREY = "#70818B"
    BLUE = "#0072B2"
    ORANGE = "#C05110"
    GREEN = "#08765B"
    PURPLE = "#85547D"
    DARK = "#3A5262"
    GRID = "#D8E1E5"
    TINT = "#EDF4F7"
    PALE = "#F5F7F8"

    def card(ax, x, y, width, height, heading, details, emphasize=False):
        box = FancyBboxPatch(
            (x, y), width, height, transform=ax.transAxes,
            boxstyle="round,pad=0.006,rounding_size=0.013",
            lw=0.8, ec=BLUE if emphasize else GREY, fc=TINT if emphasize else PALE,
        )
        ax.add_patch(box)
        ax.text(x + width/2, y + height*.69, heading, fontsize=10,
                weight="bold", ha="center", va="center", transform=ax.transAxes)
        ax.text(x + width/2, y + height*.30, details, fontsize=8.8, ha="center",
                va="center", transform=ax.transAxes, linespacing=1.20)


    def arrow(ax, x, start, end, *, color=GREY):
        ax.add_patch(FancyArrowPatch(
            (x, start), (x, end), arrowstyle="-|>", mutation_scale=10,
            lw=1, color=color, transform=ax.transAxes, zorder=0,
        ))


    with mpl.rc_context():
        mpl.rcdefaults()
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK,
            "axes.edgecolor": GREY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
        })


        figure, ax = plt.subplots(figsize=(WIDTH, 4.95))
        figure.subplots_adjust(left=.02, right=.98, top=.998, bottom=.01)
        ax.axis("off")
        ax.text(.238, .959, "A  SMART-OM", ha="center", va="center",
                fontsize=12, weight="bold", transform=ax.transAxes)
        ax.text(.762, .959, "B  OralTriD", ha="center", va="center",
                fontsize=12, weight="bold", transform=ax.transAxes)
        ax.plot([.50, .50], [.009, .985], color=GRID, lw=.8, transform=ax.transAxes)

        left, right, width = .011, .535, .454
        paired, c1 = smart["paired"], smart["c1"]
        classes = c1["class_records"]
        card(ax, left, .761, width, .135, f"{smart['records']} lesion annotation records",
             f"{smart['raw_via_files']} VIA files")
        card(ax, left, .522, width, .135, f"{paired['records']} paired records",
             f"{paired['unique_sha']} unique photographs\n{paired['known_patients']} verified patients")
        card(ax, left, .247, width, .163, f"{c1['records']} records eligible for C1",
             f"{c1['unique_sha']} photos, {c1['known_patients']} patients\n"
             f"{classes['02. Variation from normal']} normal variation, {classes['03. OPMD']} OPMD", True)
        card(ax, left, .009, width, .142, "Fixed SMART-OM target (C3)",
             f"{smart_target['unique_sha']} OPMD photos, {smart_target['known_patients']} patients", True)
        arrow(ax, .238, .759, .664)
        arrow(ax, .238, .520, .417)
        arrow(ax, .238, .245, .158)
        ax.text(.253, .709, f"{smart['records']-paired['records']} unresolved photo links",
                fontsize=8.5, color=MEDIUM, va="center", transform=ax.transAxes)
        ax.text(.253, .468, f"{paired['excluded_missing_patient_ids']} unverifiable IDs\n"
                f"{paired['empty_masks']} unusable mask", fontsize=8.5, color=MEDIUM,
                va="center", transform=ax.transAxes, linespacing=1.20)
        ax.text(.253, .197, f"From {classes['03. OPMD']} OPMD photos",
                fontsize=8.5, color=MEDIUM, va="center", transform=ax.transAxes)

        raw, core = oral["raw"], oral["core"]
        card(ax, right, .761, width, .135, f"{raw['records']} paired release records",
             f"{raw['unique_sha']} photos, {raw['duplicate_sha_groups']} duplicate groups")
        card(ax, right, .522, width, .135, f"{core['records']} core records",
             f"{core['unique_sha']} photos, {core['duplicate_sha_groups']} duplicate groups")
        card(ax, right, .247, width, .163, "Three historical C2 protocols",
             "Record split, exact-image grouping,\nand development deduplication", True)
        card(ax, right, .009, width, .142, "Common main test and C3 target",
             f"{oral_target['unique_images']} unique photos\nPatient count unavailable", True)
        arrow(ax, .762, .759, .664)
        arrow(ax, .762, .520, .417)
        arrow(ax, .762, .245, .158)
        ax.text(.777, .709, f"{raw['records']-core['records']} cross-label records",
                fontsize=8.5, color=MEDIUM, va="center", transform=ax.transAxes)

        figure.H=4.95*72
        save(figure,"A",{"historical_split":11,"source":"archived eligibility plot"})

def figure_s2():
    path=AUDIT/"C3_ADDITIONAL_SPLIT_COMPARISON.csv"
    sources[path.name]=sha(path.read_bytes())
    with path.open(encoding="utf-8-sig",newline="") as fp:
        rows=list(csv.DictReader(fp))
    values={(r["target"],r["model"],r["split_seed"]):r for r in rows}
    assert len(rows)==len(values)==12
    f=canvas(5.88)
    txt(f,13,14,"Model",9.2,True)
    txt(f,120,14,"Split",9.0,True,"center")
    txt(f,228,14,"Transfer − within dataset (pp)",8.85,True,"center")
    txt(f,361,14,"Estimate",8.65,True,"right")
    txt(f,416,14,"95% CI",8.85,True,"center")
    ax=axes(f,143,36,169,323)
    ax.set(xlim=(-75,5),ylim=(323,0))
    xs=np.arange(-75,1,15)
    ticks(ax,xs)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Dice difference (percentage points)",fontsize=8.75,labelpad=4.0)
    for i,target in enumerate(("SMART-OM","OralTriD")):
        y=36+i*165
        strip(f,y,18)
        panel(f,14,y,chr(65+i),target+" target",9.25)
        txt(f,457,y,["16 patients, 26 OPMD images per split","160, 159 and 159 unique images by split"][i],8.5,align="right")
        ax.vlines(xs,y-36+10,y-36+156,lw=.52,color=GRID)
        ax.vlines(0,y-36+10,y-36+156,lw=1.08,color=SUB)
        for j,(model,marker,color) in enumerate([("U-Net","o",BLUE),("SegFormer MiT-B0","s",ORANGE)]):
            for k,seed in enumerate(("11","23","37")):
                row=values[target,model,seed]
                assert row["metric"]=="dice" and row["training_seed"]=="101" and row["within_source"]==target
                assert row["cross_source"]==("OralTriD" if i==0 else "SMART-OM")
                assert (row["units"],row["images"])==(("16","26") if not i else (("160",)*2 if k==0 else ("159",)*2))
                point,lower,upper=[float(row[key]) for key in ("effect_pp","ci_low_pp","ci_high_pp")]
                assert abs(point-100*(float(row["cross"])-float(row["within"])))<1e-9
                assert -75<lower<=point<=upper<5
                assert row["valid_replicates"]=="5000" and row["bootstrap_seed"]=="20260927"
                pos=y+26+j*73+k*23
                txt(f,14,pos,model,8.65)
                txt(f,120,pos,seed,8.7,align="center")
                ax.errorbar(point,pos-36,xerr=[[point-lower],[upper-point]],fmt=marker,ms=5.2,
                            color=color,lw=1.55,capsize=3.1,capthick=1.0)
                txt(f,361,pos,number(point,True),8.9,True,"right")
                txt(f,416,pos,f"[{number(lower)}, {number(upper)}]",8.65,align="center")
            if not j:line(f,12,y+85,463)
    line(f,11,395,W-11)
    txt(f,13,408,"Negative differences indicate lower Dice after transfer. All fits used training seed 101.",8.6,color=SUB)
    save(f,"S2",{"points":len(values),"training_seed":101,"unit":"percentage points","axis_limits":[-75,5]})

def main():
    global OUT, CHECK, SUPPLEMENT
    parser=argparse.ArgumentParser(description="Rebuild the oral segmentation figures from aggregate data.")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--supplement",type=Path,default=ROOT/"supplement")
    parser.add_argument("--draft",action="store_true")
    args=parser.parse_args()
    OUT=args.out
    CHECK=OUT/"checks"
    SUPPLEMENT=args.supplement
    CHECK.mkdir(exist_ok=True,parents=True)
    for fn in [figure_a,figure_b,figure_c,figure_d,figure_e,lambda:forest("F"),lambda:forest("G"),figure_s1,figure_s2]:
        fn()
    path=CHECK/("draft.json" if args.draft else "figures.json")
    path.write_text(json.dumps(dict(figures=records,source_sha256=sources,matplotlib=mpl.__version__),indent=2)+"\n")

if __name__=="__main__":
    main()
