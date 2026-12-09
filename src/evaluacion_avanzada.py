"""KORI IA12 V2: evaluación exploratoria; no modifica V1.
Ejecutar desde la raíz: python src/evaluacion_avanzada.py [--tabpfn]
"""
import argparse, json, csv, platform
from pathlib import Path
from datetime import date, timedelta
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import fbeta_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from run_experiment import score, probs, plot_conf, FEATURES, ROOT, load_daily

SEED=42
OUT=ROOT/'results_v2'

def quantile(s, alpha=.1):
    s=np.asarray(s); k=int(np.ceil((len(s)+1)*(1-alpha)))
    # Puntajes acotados en [0,1]; 1 equivale a aceptar siempre esa clase.
    return float(np.sort(s)[k-1]) if 0<k<=len(s) else 1.0

def coverage(y,p,q0,q1):
    sets=np.column_stack([p<=q0,1-p<=q1]); ok=sets[np.arange(len(y)),y]; sz=sets.sum(1)
    return dict(q_normal=q0,q_alerta=q1,coverage=float(ok.mean()),coverage_normal=float(ok[y==0].mean()),coverage_alerta=float(ok[y==1].mean()),mean_size=float(sz.mean()),ambiguous_rate=float((sz==2).mean()),empty_rate=float((sz==0).mean()))

def threshold(y,p):
    ts=np.arange(.05,.96,.05)
    vals=[fbeta_score(y,p>=t,beta=2,zero_division=0) for t in ts]
    i=int(np.argmax(vals)); return float(round(ts[i],2)),float(vals[i])

def interval(y,p,t,base,block=7):
    rng=np.random.default_rng(SEED); n=len(y); vals=[]
    for _ in range(1000):
        ix=np.concatenate([np.arange(s,s+block) for s in rng.integers(0,n-block+1,int(np.ceil(n/block)))])[:n]
        if len(np.unique(y[ix]))<2: continue
        vals.append(f1_score(y[ix],p[ix]>=t,average='macro',labels=[0,1],zero_division=0)-f1_score(y[ix],base[ix],average='macro',labels=[0,1],zero_division=0))
    return {'block_observations':block,'valid_replicates':len(vals),'percentile_95':np.percentile(vals,[2.5,97.5]).tolist() if vals else None}

def main(tab=False):
    OUT.mkdir(exist_ok=True); dates,x,y,_=load_daily(ROOT/'data'/'datos_diarios.csv'); n=len(y); a=int(.6*n); b=int(.8*n)
    assert a==192 and b==256, 'Dataset diferente; revisar protocolo antes de ejecutar.'
    tr,cal,te=x[:a],x[a:b],x[b:]; yt,yc,ye=y[:a],y[a:b],y[b:]
    folds=[(np.arange(48),np.arange(48,96)),(np.arange(96),np.arange(96,a))]
    for i,j in folds: assert len(set(yt[i]))==len(set(yt[j]))==2
    prior={d:int(v) for d,v in zip(dates,y)}
    persistence=np.array([prior.get(str(date.fromisoformat(d)-timedelta(days=1)),0) for d in dates[b:]])
    available=sum(str(date.fromisoformat(d)-timedelta(days=1)) in prior for d in dates[b:])
    rep={'status':'exploratorio: prueba V1 ya examinada','seed':SEED,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__},'folds':[{'train_n':len(i),'train_alerts':int(yt[i].sum()),'validation_n':len(j),'validation_alerts':int(yt[j].sum())} for i,j in folds], 'metrics':{'mayoria':score(ye,np.zeros(len(ye))),'persistencia':score(ye,persistence)},'persistence_previous_day_available':available,'models':{}}
    specs={'logistica':(Pipeline([('imp',SimpleImputer()),('scale',StandardScaler()),('model',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED))]),{'model__C':[.1,1,10]}),'arbol':(Pipeline([('imp',SimpleImputer()),('model',DecisionTreeClassifier(class_weight='balanced',random_state=SEED))]),{'model__max_depth':[2,3,4],'model__min_samples_leaf':[5,12]}),'bosque':(Pipeline([('imp',SimpleImputer()),('model',RandomForestClassifier(n_estimators=180,class_weight='balanced_subsample',random_state=SEED,n_jobs=2))]),{'model__max_depth':[4,None],'model__min_samples_leaf':[2,5]})}
    if tab:
        from tabpfn import TabPFNClassifier
        from importlib.metadata import version
        rep['versions']['tabpfn']=version('tabpfn')
        specs['tabpfn']=(Pipeline([('imp',SimpleImputer()),('model',TabPFNClassifier(device='cpu'))]),{})
    fitted={}
    for name,(est,grid) in specs.items():
        print('Evaluando',name,flush=True)
        if grid:
            gs=GridSearchCV(est,grid,cv=folds,scoring='average_precision',n_jobs=1).fit(tr,yt); best=gs.best_estimator_; params=gs.best_params_
        else: best=est.fit(tr,yt);params={'device':'cpu','otros':'predeterminados'}
        # Umbral con predicciones fuera de muestra, exclusivamente en entrenamiento.
        valp=[]; valy=[]
        for i,j in folds:
            mod=clone(best).fit(tr[i],yt[i]);valp.extend(probs(mod,tr[j]));valy.extend(yt[j]);del mod
        t,f2=threshold(np.array(valy),np.array(valp)); pc=probs(best,cal);pt=probs(best,te)
        q=quantile(np.where(yc==1,1-pc,pc));q0=quantile(pc[yc==0]);q1=quantile(1-pc[yc==1])
        m=score(ye,pt,t);rep['metrics'][name]=m
        rep['models'][name]={'params':params,'validation_f2':f2,'default_threshold_metrics':score(ye,pt,.5),'global':coverage(ye,pt,q,q),'mondrian':coverage(ye,pt,q0,q1),'delta_f1_vs_majority_block_bootstrap':interval(ye,pt,t,np.zeros(len(ye),dtype=int))}
        plot_conf(ye,pt,t,OUT/f'{name}_matriz.png',f'{name}: prueba exploratoria');plot_conf(ye,pt,t,OUT/f'{name}_matriz_normalizada.png',f'{name}: prueba normalizada',True)
        with (OUT/f'{name}_predicciones.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['fecha','real','prob_alerta','predicha','mondrian_normal','mondrian_alerta']);w.writerows(zip(dates[b:],ye,pt,(pt>=t).astype(int),(pt<=q0).astype(int),(1-pt<=q1).astype(int)))
        if name=='bosque': fitted[name]=best
        print(name,'umbral',t,'F1 macro',round(m['f1_macro'],3),'recall alerta',m['recall_alerta'],'Mondrian',rep['models'][name]['mondrian'],flush=True)
    # Control negativo artificial: proxy construido con etiqueta SOLO en train;
    # en prueba se rompe deliberadamente esa asociación, sin utilizar sus etiquetas.
    rng=np.random.default_rng(SEED); ztr=yt+rng.normal(0,.05,len(yt)); zte=rng.permutation(rng.choice(ztr,len(ye),replace=True))
    rf=fitted['bosque']; aug=clone(rf).fit(np.column_stack([tr,ztr]),yt); p=probs(aug,np.column_stack([te,zte])); t=rep['metrics']['bosque']['threshold']
    rep['spurious_control']={'description':'proxy sintético de etiqueta en entrenamiento, independiente en prueba; control negativo, nunca predictor operativo','clean_metrics':rep['metrics']['bosque'],'augmented_metrics':score(ye,p,t),'proxy_impurity_importance':float(aug.named_steps['model'].feature_importances_[-1]),'threshold_fixed':t}
    (OUT/'evaluacion_v2.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print('V2 COMPLETADA:',OUT,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tabpfn',action='store_true');main(p.parse_args().tabpfn)
