"""Train the Nutri-Score model on Spanish Open Food Facts products. Run after 01 and 02:
    uv run python training/03_train.py
"""
import pandas as pd, numpy as np, joblib, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'training'/'work'; OUT=ROOT/'data'
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
df=pd.read_parquet(DATA/'graded.parquet')
df=df[df.group!='alcohol']
NUM=['energy_kcal','fat','saturated_fat','carbohydrates','sugars','fiber','proteins','salt']
GROUPS=['beverages','salty_snacks','biscuits_cakes','chocolate_sweets','cheese','dairy_desserts','breakfast_cereals','nuts','fats_oils','other']
df=df.dropna(subset=['energy_kcal','fat','sugars','salt','proteins'])
# sanity: drop impossible values
for c in NUM: df=df[(df[c].isna())|((df[c]>=0)&(df[c]<= (900 if c=='energy_kcal' else 100)))]
df=df.drop_duplicates('code')
# keep the products used in eval/ out of training, so the end-to-end evaluation is fair
EVAL_CODES=set((OUT/'eval_codes.txt').read_text().split())
df=df[~df.code.astype(str).isin(EVAL_CODES)]
print('training rows after removing eval products', len(df))
GRADES=list('abcde')
X=df[NUM].copy(); X['group']=pd.Categorical(df.group,categories=GROUPS).codes
y=df.grade.map({g:i for i,g in enumerate(GRADES)})
Xtr,Xte,ytr,yte,dtr,dte=train_test_split(X,y,df,test_size=0.2,random_state=42,stratify=y)
t=time.time()
m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.08,max_leaf_nodes=48,categorical_features=[X.columns.get_loc('group')],
                                 l2_regularization=1.0,early_stopping=True,validation_fraction=0.1,random_state=42)
m.fit(Xtr,ytr); print('fit',round(time.time()-t,1),'s iters',m.n_iter_)
p=m.predict(Xte)
def rep(name,yt,pp):
    acc=accuracy_score(yt,pp); f1=f1_score(yt,pp,average='macro'); w1=np.mean(np.abs(np.asarray(yt)-np.asarray(pp))<=1)
    print(f'{name:38} acc={acc:.3f} macroF1={f1:.3f} within1={w1:.3f} n={len(yt)}'); return dict(model=name,accuracy=round(acc,3),macro_f1=round(f1,3),within_one=round(w1,3),n=len(yt))
rows=[rep('model, all test',yte,p)]
Xm=Xte.copy(); Xm['fiber']=np.nan
rows.append(rep('model, fiber hidden',yte,m.predict(Xm)))
snack=dte.group.isin(['salty_snacks','biscuits_cakes','chocolate_sweets','dairy_desserts','breakfast_cereals','nuts']).values
rows.append(rep('model, snack groups',yte[snack],p[snack]))
# formula with label data only (2023 general foods), fvl unknown -> 0, missing fiber -> 0
def pts(v,th): return int(np.sum(np.asarray(v)>np.asarray(th)))
SUG=[3.4,6.8,10,14,17,20,24,27,31,34,37,41,44,48,51]; SAT=list(range(1,11)); SALT=[round(0.2*i,1) for i in range(1,21)]
EN=[335*i for i in range(1,11)]; PRO=[2.4,4.8,7.2,9.6,12,14,17]; FIB=[3.0,4.1,5.2,6.3,7.4]
def formula(r):
    kj=r.energy_kcal*4.184
    N=pts(kj,EN)+pts(r.sugars,SUG)+pts(r.saturated_fat if r.saturated_fat==r.saturated_fat else 0,SAT)+pts(r.salt,SALT)
    fib=r.fiber if r.fiber==r.fiber else 0
    P=pts(fib,FIB)+(pts(r.proteins,PRO) if N<11 else 0)
    s=N-P
    return 0 if s<=0 else 1 if s<=2 else 2 if s<=10 else 3 if s<=18 else 4
fp=np.array([formula(r) for r in Xte.itertuples()])
rows.append(rep('formula with label data only',yte,fp))
# baseline: guess the most common grade of the product type
maj=dtr.groupby('group').grade.agg(lambda s:s.mode()[0]).map({g:i for i,g in enumerate(GRADES)})
bp=dte.group.map(maj).values
rows.append(rep('baseline: typical grade of the type',yte,bp))
print(classification_report(yte,p,target_names=GRADES,digits=3))
print(confusion_matrix(yte,p))
proba=m.predict_proba(Xte).max(1)
for th in [0.5,0.6,0.7]:
    k=proba>=th; print(f'conf>={th}: coverage {k.mean():.2f} acc {accuracy_score(yte[k],p[k]):.3f}  acc below {accuracy_score(yte[~k],p[~k]):.3f}')
joblib.dump({'model':m,'features':NUM+['group'],'groups':GROUPS,'grades':GRADES,'version':'hgb-off-es-2026-11-28'},OUT/'nutriscore_model.joblib',compress=3)
pd.DataFrame(rows).to_csv(OUT/'model_metrics.csv',index=False)
Xte.assign(grade=yte.map(dict(enumerate(GRADES))),code=dte.code.values).to_csv(DATA/'test_split.csv',index=False)
import os; print('model size KB',os.path.getsize(OUT/'nutriscore_model.joblib')//1024)
