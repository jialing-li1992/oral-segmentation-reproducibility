"""Rebuild manuscript Tables 10–17 from controlled summaries, then check rendered cells."""
import argparse, csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'supplement/controlled'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,default=T,help='Directory with Controlled S1 through S4')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
if args.output.resolve().is_relative_to(ROOT):
 parser.error('Use a new directory outside the release')
args.output.mkdir(mode=0o700)
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
models={'unet':'U-Net','segformer_mit_b0':'SegFormer MiT-B0'}
u,s=models
groups={'C1':('C1','full'),'A16':('C2_A','registered_exposure'),'A160':('C2_A','full'),'A144':('C2_A','not_registered'),'B':('C2_B','full'),'C':('C2_A','alternate_reference')}
cnames={'C1':'C1 · 25 patients','A16':'C2-A · 16 exposed','A160':'C2-A · all 160','A144':'C2-A · other 144','B':'C2-B · all 160','C':'C2-C · 16 exposed'}
contrast=['control_alternate_minus_canonical','exposure_alternate_minus_canonical','reference_by_arm_difference_in_differences']

effects=read(args.input/'Controlled_S1_paired_effects.csv')
seeds=read(args.input/'Controlled_S2_seed_effects.csv')
abs_rows=read(args.input/'Controlled_S3_absolute_performance.csv')

def eff(g,m,metric='dice',point='best',con='arm_effect',seed=None):
 e,c=groups[g]
 rows=effects if seed is None else seeds
 a=[r for r in rows if (r['experiment'],r['cohort'],r['model'],r['metric'],r['checkpoint'],r['contrast'])==(e,c,m,metric,point,con) and (seed is None or r['seed']==str(seed))]
 assert len(a)==1,(g,m,metric,point,con,seed,len(a))
 return a[0]
def val(x,mul=100,sign=True,p=2):
 n=float(x)*mul
 return format(n,('+' if sign and round(n,p)!=0 else '')+'.'+str(p)+'f').replace('-','−')
def ci(r,mul=100,kind='',sep=', '):
 return '['+sep.join(val(r[kind+'ci_'+k],mul,False) for k in ('low','high'))+']'
def delta(r,mul=100):return val(r['estimate'],mul)
def dc(r,mul=100):return delta(r,mul)+' '+ci(r,mul)
def seedvals(g,m,point='best',con='arm_effect'):return [val(eff(g,m,point=point,con=con,seed=z)['estimate']) for z in (101,202,303)]
def pick(rows,**kw):
 a=[r for r in rows if all(r[k]==v for k,v in kw.items())]
 assert len(a)==1,(kw,len(a))
 return a[0]
match=read(T/'R3_matching.csv')
part=read(T/'R3_partitions.csv')
m1,m2=match
def image_counts(partition):
 a,b=[pick(part,experiment=e,partition=partition,arm='control') for e in ('C1','C2-A')]
 return [a['images']+' images, '+a['patients']+' patients',b['images']+' image identities']
def residual_text(k1,k2,p=2):return [' / '.join(f'{float(row[k]):.{p}f}' for k in [k1,k2]) for row in match]
tables={}
def add(n,title,cols,data,widths,note,left=1,br=False):
 assert all(len(row)==len(cols)==len(widths) for row in data)
 tables[n]=(title,cols,data,widths,note,left,br)
 with (args.output/f'Table_{n}.csv').open('x',newline='') as f:csv.writer(f).writerows([cols]+data)
add(10,'Fixed targets, training sets and replacement matching',
 ['Design feature','C1  SMART-OM','C2-A  OralTriD'],[
 ['Test per arm',*image_counts('test')],['Validation per arm',*image_counts('validation')],['Training per arm',*image_counts('train')],
 ['Shared training base',m1['common_training_images']+' images, '+m1['common_training_patients']+' patients',m2['common_training_images']+' identities'],
 ['Replacement','One other photo of each test patient','Same test photo with a different mask'],
 ['Exact match variables','Category, diagnosis set, site, area band, 500-pixel width and height bins','Category, area band and exact width and height'],
 ['Matched pairs',*[r['matched_on_all_required_strata']+' / '+r['matched_pairs'] for r in match]],
 ['Mean area (%), donor / replacement',*residual_text('mean_donor_area_pct','mean_replacement_area_pct')],
 ['Absolute area gap (pp), median / max',*residual_text('median_abs_area_diff_pp','max_abs_area_diff_pp',3)],
 ['Log-size gap, median / max',*residual_text('median_log_dimension_distance','max_log_dimension_distance',3)]
 ],[1.82,2.51,2.27],'Matching compares the two training alternatives. Area is the foreground fraction. The size gap is the Euclidean distance between log dimensions. C2-B retained all 430 control images and references. Patient and lesion linkage is unknown in OralTriD.',3,True)
short={u:'U-Net',s:'SegFormer'}
def armrow(g,m):
 r=eff(g,m)
 return [short[m],val(r['left'],sign=False),val(r['right'],sign=False),dc(r),ci(r,kind='simultaneous_') if r['simultaneous_ci_low'] else '—']
add(11,'C1 paired Dice on the same 25 patients',['Model','Isolated (%)','Exposed (%)','Difference, pp [95% CI]','98.75% CI'],[armrow('C1',m) for m in models],[1.07,.94,.96,2.05,1.58],
 'Exposed minus isolated. The intervals resample patients. The 98.75% intervals account for four primary contrasts. SegFormer denotes MiT-B0 throughout. All main tables use validation-selected weights unless stated otherwise. Differences are calculated before rounding.')
add(12,'C2-A paired Dice on fixed image identities',['Target','Model','Isolated (%)','Exposed (%)','Difference, pp [95% CI]','98.75% CI'],[[t]+armrow(g,m) for g,t in [('A16','16'),('A160','160'),('A144','144')] for m in models],[.60,.93,.78,.8,1.95,1.54],
 'The 16 prespecified exposed images constitute the primary target. The complete set of 160 and the remaining 144 are descriptive. The intervention arm trained on the 16 photographs with alternate masks. Both arms were scored on canonical masks. Dashes denote comparisons outside the primary family.',2,True)
add(13,'C2-B sampling weights and paired Dice on all 160 images',['Model','Uniform (%)','Weighted (%)','Difference, pp [95% CI]','Seed SD (pp)'],[armrow('B',m)[:-1]+[val(eff('B',m)['seed_effect_sd'],sign=False)] for m in models],[1.1,.96,1.0,2.30,1.24],
 'Weighted minus uniform. See the manuscript for the validation and sampling details.')
data=[]
for m in models:
 for label,con in zip(['Isolated (%)','Exposed (%)','Arm gap (pp)'],contrast):
  r=eff('C',m,con=con)
  data.append([short[m],label,*[val(r[t],sign=con==contrast[-1]) for t in ('left','right')],dc(r)])
add(14,'C2-C rescoring identical predictions on 16 images',['Model','Quantity','Canonical','Alternate','Change, pp [95% CI]'],data,[1.04,1.25,1.0,.97,2.34],
 'Change is alternate minus canonical. The arm gap is exposed minus isolated. Its change is the difference in differences. The alternate masks were the labels used to train the exposed arm. Each image contributed one alternate version. All intervals here are descriptive.')
keys=['C1','A16','A160','A144','B','C']
tag={'C1':'C1','A16':'A, 16','A160':'A, 160','A144':'A, 144','B':'B, 160','C':'C, 16'}
data=[]
for point in ('best','final'):
 for g in keys:
  for m in models:
   con=contrast[-1] if g=='C' else 'arm_effect'
   r=eff(g,m,point=point,con=con)
   data.append([('V ' if point=='best' else 'F ')+tag[g],short[m],*seedvals(g,m,point,con),val(r['seed_effect_sd'],sign=False),dc(r)])
add(15,'Dice contrasts by training seed and checkpoint',['Set','Model','101','202','303','SD','Mean [95% CI]'],data,[.93,1.0,.63,.63,.63,.55,2.23],
 'All entries are percentage points. V denotes the validation maximum and F update 6,000. A, B and C denote C2-A, C2-B and C2-C. Numbers indicate image counts. C1 includes 25 patients. C is the change in the arm gap with an alternate reference. SD is the sample standard deviation of three seed differences. The intervals resample cases, conditional on the three fitted pairs.',2,True)
data=[]
def pair(r,suffix):return ' / '.join(str(int(float(r[k+suffix]))) for k in ['left','right'])
for point in ('best','final'):
 for g in keys[:-1]:
  for m in models:
   f=eff(g,m,'empty_failure',point);a=eff(g,m,'assd',point);di=eff(g,m,'dice',point)
   data.append([('V ' if point=='best' else 'F ')+tag[g],short[m],f['n_images_seed_pairs'],pair(f,'_empty_failures'),' / '.join(val(f[k],sign=False,p=1) for k in ('left','right')),pair(di,'_zero_dice'),' / '.join(a[k] for k in ('n_left_defined','n_right_defined')),a['n_paired_defined'],a['n_units_defined']])
add(16,'Empty masks, zero Dice and effective denominators',['Set','Model','N','Empty','Empty (%)','Zero Dice','Valid','Pairs','Units'],data,[.87,.98,.4,.68,.99,.66,.92,.5,.6],
 'Labels follow Table 15. Each pair reads control / intervention. N is the number of image–seed observations per arm. All contribute to Dice, IoU and recall. Zero Dice includes empty predictions and disjoint nonempty predictions. Valid gives per-arm counts for precision, ASSD and HD95. Pairs gives jointly defined observations. Units gives patients or identities with at least one defined pair. C2-C uses the same predictions as A, 16. Additional file 2, Controlled S4 gives per-seed counts.',2,True)
data=[]
for g in keys[:-1]:
 for m in models:
  ex,co=groups[g]
  for arm in ('control','exposure'):
   r=pick(abs_rows,model=m,experiment=ex,checkpoint='best',cohort=co,seed='pooled',arm=arm)
   data.append([tag[g],short[m],'Control' if arm=='control' else ('Weight' if g=='B' else 'Exposed'),*[val(r[k],sign=False) for k in ('iou','precision','recall')],*[val(r[k],1,False) for k in ('assd','hd95')]])
add(17,'Secondary scores at validation-selected checkpoints',['Set','Model','Arm','IoU (%)','Precision (%)','Recall (%)','ASSD (px)','HD95 (px)'],data,[.69,1.0,.86,.71,.88,.76,.85,.85],
 'A and B identify the C2-A and C2-B experiments. Each arm uses its own defined observations, with equal weighting of evaluable units. See Table 16 for denominators. Distances are in original pixels. Lower distances indicate closer boundaries. Controlled S1 reports paired differences with intervals, including diagonal-normalized distances. Controlled S3 gives absolute values by seed and checkpoint.',3,True)

summary={}
for n in range(10,18):
 name=f'Table_{n}.csv'
 with (T/name).open(encoding='utf-8-sig') as file:
  old=list(csv.reader(file))
 with (args.output/name).open() as file:
  new=list(csv.reader(file))
 if len(old)!=len(new):
  raise ValueError('Table row count mismatch')
 errors=[(i,j) for i,(a,b) in enumerate(zip(old,new)) for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
 summary[name]={'rows':len(old)-1,'cells':sum(map(len,old)),'mismatches':errors}
print(json.dumps(summary,indent=2))
if any(r['mismatches'] for r in summary.values()):
 raise SystemExit(1)
