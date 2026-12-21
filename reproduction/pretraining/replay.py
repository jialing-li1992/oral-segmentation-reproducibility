"""从汇总独立复算四格、种子合并和两张图的数据关系，不重建病例区间。"""
import csv, json, math, statistics, hashlib, argparse, sys
from pathlib import Path
from itertools import product
BASE=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def indexed(data,fields):
    result={tuple(r[k] for k in fields.split()):r for r in data}
    require(len(result)==len(data),"Duplicated key")
    return result

def replay(root):
    a=root/"aggregate"
    stats=lambda name:read(a/("PRETRAINING_"+name+".csv"))
    plan=read(root/"01_protocol/TRAINING_MATRIX.csv")
    fits=read(a/"FIT_AUDIT.csv")
    cells=stats("INFERENCE_MATRIX")
    require(len(plan)==len(fits)==24 and {r["run_id"] for r in plan}=={r["run_id"] for r in fits},"Training registry")
    require(all((r["steps"],r["draws"],r["validations"])==("6000","48000","60") for r in fits),"Budget")
    trained=indexed(fits,"run_id")
    checked=indexed(cells,"run_id checkpoint target")
    require(len(checked)==96,"Evaluation matrix")
    for (rid,cp,t),r in checked.items():
        require(r["step"]==(trained[rid,]["best_step"] if cp=="best" else "6000"),"Selection")
        require((r["n_images"],r["n_units"])==(("26","16") if t=="SMART-OM" else ("160","160")),"Cohort")
    key="architecture target checkpoint seed"
    table=indexed(stats("BOOTSTRAP_RESULTS"),key+" contrast")
    other=indexed(read(a/"INDEPENDENT_DICE_RESULTS.csv"),key+" contrast")
    require(len(table)==288 and set(table)==set(other),"Independent table coverage")
    metrics=indexed(stats("FULL_METRICS"),key+" condition")
    wide=indexed(stats("DICE_CONTRASTS"),key)
    effects=indexed(stats("INTERACTION_EFFECTS"),key)
    errors=[]
    def equal(x,y):
        d=abs(float(x)-float(y))
        require(math.isfinite(d) and d<=1e-9,"Discrepancy above tolerance")
        errors.append(d)
    expected=set(product(("DEEPLABV3PLUS","SEGFORMER"),("SMART-OM","OralTriD"),("best","final"),("101","202","303","pooled")))
    require(set(wide)==expected and len(effects)==8,"Contrast scope")
    for k in sorted(expected):
        A,B,C,D=[float(metrics[k+(v,)]["dice"]) for v in "ABCD"]
        contrasts=dict(A=A,B=B,C=C,D=D,gain_in=C-A,gain_cross=D-B,gap_scratch=B-A,gap_pretrained=D-C,interaction=(D-B)-(C-A))
        for label,x in contrasts.items():
            q=k+(label,)
            r=table[q]
            equal(x,r["estimate"])
            equal(x,wide[k][label])
            if k[-1]=="pooled":
                obs=[float(table[k[:3]+(s,label)]["estimate"]) for s in ("101","202","303")]
                equal(x,statistics.fmean(obs))
                equal(r["seed_sd"],statistics.stdev(obs))
                equal(x,effects[k][label])
            else:require(r["seed_sd"]=="","Undefined seed dispersion")
            require(r["generator"]=="PCG64" and r["bootstrap_seed"]=="20260927" and r["valid_replicates"]=="5000" and r["family_size"]=="4","Resampling metadata")
            interval=[float(r[z]) for z in ("lo9875","lo95","hi95","hi9875")]
            require(interval==sorted(interval),"Interval order")
            for name in ("estimate","lo95","hi95","lo9875","hi9875","seed_sd"):
                if r[name] or other[q][name]:equal(r[name],other[q][name])
    fig=indexed(read(a/"FIGURE_DATA.csv"),"figure architecture target contrast")
    require(len(fig)==28,"Plot coverage")
    for (f,m,t,label),r in fig.items():
        require(label in (list("ABCD") if f=="S3" else ["gap_scratch","gap_pretrained","interaction"]),"Plot role")
        for name in ("estimate","lo95","hi95"):equal(r[name],table[m,t,"best","pooled",label][name])
    return dict(status="PASS",registered_fits=len(fits),evaluations=len(cells),contrast_rows=len(table),figure_marks=len(fig),numeric_checks=len(errors),max_abs_error=max(errors),scope="Aggregate consistency only. No case resampling or model training.")
if __name__=="__main__":
    print(json.dumps(replay(BASE),indent=2))
