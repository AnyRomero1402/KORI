"""Experimento reproducible con partición temporal, bootstrap SHAP y predicción conforme.
Ejecutar: python src/run_experiment.py [--fast]
"""
import argparse
import csv
import json
import platform
from pathlib import Path
import sys
import warnings
import numpy as np
import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             classification_report, average_precision_score, brier_score_loss)
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_data import prepare,load_daily,FEATURES,THRESHOLD_PM25

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
RESULTS=ROOT/'results'
FIG=RESULTS/'figures'
MODELS=ROOT/'models'
RNG_SEED=42
ALPHA=.10
CLASSES=['Normal (≤15)','Alerta (>15)']

def probs(est,x):
    p=est.predict_proba(x)
    if p.shape[1]==1: return np.full(len(x), int(est.classes_[0]),dtype=float)
    return p[:,list(est.classes_).index(1)]

def score(y, p, threshold=.5):
    pred=(p>=threshold).astype(int)
    rep=classification_report(y,pred,labels=[0,1],target_names=['Normal','Alerta'],output_dict=True,zero_division=0)
    return {'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'precision_macro':float(precision_score(y,pred,average='macro',zero_division=0)),
            'recall_macro':float(recall_score(y,pred,average='macro',zero_division=0)),
            'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),
            'precision_alerta':float(rep['Alerta']['precision']),
            'recall_alerta':float(rep['Alerta']['recall']),
            'f1_alerta':float(rep['Alerta']['f1-score']),
            'ap_alerta':float(average_precision_score(y,p)) if sum(y)>0 else None,
            'brier':float(brier_score_loss(y,p)),
            'clases':{c:rep[c] for c in ['Normal','Alerta']},
            'confusion':confusion_matrix(y,pred,labels=[0,1]).tolist(),
            'threshold':float(threshold)}

def conformal_quantile(y_cal,p_cal,alpha=ALPHA):
    nonconf=np.where(y_cal==1,1-p_cal,p_cal)
    n=len(y_cal)
    k=min(n,int(np.ceil((n+1)*(1-alpha))))
    q=float(np.sort(nonconf)[k-1])
    return q

def conformal_sets(p,q):
    return np.column_stack([p<=q, 1-p<=q])  # k=0: score=p ; k=1: score=1-p

def conf_summary(y,p,q):
    sets=conformal_sets(p,q)
    cover=sets[np.arange(len(y)),y]
    sizes=sets.sum(axis=1)
    return {'target':.90,'empirical_coverage':float(cover.mean()),
            'mean_size':float(sizes.mean()),'singleton_rate':float((sizes==1).mean()),
            'ambiguous_rate':float((sizes==2).mean()),
            'empty_rate':float((sizes==0).mean()),
            'coverage_normal':float(cover[y==0].mean()) if any(y==0) else None,
            'coverage_alerta':float(cover[y==1].mean()) if any(y==1) else None}

def choose_threshold_cv(fitted_model,x,y):
    """Sólo usa entrenamiento, nunca calibración o test."""
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=RNG_SEED)
    p=cross_val_predict(fitted_model,x,y,cv=cv,method='predict_proba')[:,1]
    candidates=np.arange(.20,.71,.05)
    from sklearn.metrics import fbeta_score
    candidates_scores=[fbeta_score(y,p>=t,beta=2,zero_division=0) for t in candidates]
    ix=int(np.argmax(candidates_scores))
    return float(round(candidates[ix],2)),float(candidates_scores[ix])

def plot_conf(y,p,threshold,filename,title,normalize=False):
    pred=(p>=threshold).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1]); vals=cm/cm.sum(axis=1,keepdims=True) if normalize else cm
    fig,ax=plt.subplots(figsize=(5,4.3))
    im=ax.imshow(vals,cmap='Blues',vmin=0,vmax=(1 if normalize else max(1,cm.max())))
    for i in range(2):
        for j in range(2):
            v=cm[i,j]; text=f'{100*vals[i,j]:.1f}%\n(n={v})' if normalize else f'{v}'
            ax.text(j,i,text,ha='center',va='center',color='white' if vals[i,j]>.55*(1 if normalize else cm.max()) else '#111827',fontsize=11)
    ax.set_xticks([0,1],['Normal','Alerta']);ax.set_yticks([0,1],['Normal','Alerta'])
    ax.set_xlabel('Clase predicha');ax.set_ylabel('Clase real');ax.set_title(title)
    fig.colorbar(im,ax=ax,shrink=.8);fig.tight_layout();fig.savefig(filename,dpi=180);plt.close(fig)

def shap_stability(tree_pipeline,x_train,y_train,x_test,model_name,fast=False):
    from sklearn.base import clone
    try:
        import shap
    except ImportError:  # p. ej., Windows con Control inteligente de aplicaciones bloquea sus DLL
        shap=None
        import kori_shap as KS
    rng=np.random.default_rng(RNG_SEED)
    n_boot=6 if fast else 15
    # Misma muestra de evaluación y fondo; bootstrap solo sobre train.
    x_eval=x_test[:min(28,len(x_test))]
    x_ref=x_train[rng.choice(len(x_train),min(64,len(x_train)),replace=False)]
    xref_imp=tree_pipeline.named_steps['imputer'].transform(x_ref)
    xeval_imp=tree_pipeline.named_steps['imputer'].transform(x_eval)
    model=tree_pipeline.named_steps['model']
    def shap_positive(mod,xe,bg):
        if shap is None: return KS.tree_shap(mod,xe,bg)[0]
        ex=shap.TreeExplainer(mod, data=bg, feature_perturbation='interventional',model_output='probability')
        vals=np.asarray(ex.shap_values(xe,check_additivity=False))
        # for most tree sklearn: (nrows,nfeatures,2); legacy: (2,nrows,nfeatures)
        if vals.ndim==3 and vals.shape[-1]==2: vals=vals[:,:,1]
        elif vals.ndim==3 and vals.shape[0]==2: vals=vals[1]
        if vals.ndim!=2 or vals.shape[1]!=len(FEATURES): raise RuntimeError(f'Forma inesperada SHAP: {vals.shape}')
        return vals
    main=shap_positive(model,xeval_imp,xref_imp)
    imports=[]
    for b in range(n_boot):
        idx=rng.choice(len(y_train),len(y_train),replace=True)
        # Evita remuestras mono-clase (muy improbable)
        if len(set(y_train[idx]))<2: continue
        next_model=clone(tree_pipeline).fit(x_train[idx],y_train[idx])
        next_ref=next_model.named_steps['imputer'].transform(x_ref)
        next_eval=next_model.named_steps['imputer'].transform(x_eval)
        imports.append(np.abs(shap_positive(next_model.named_steps['model'],next_eval,next_ref)).mean(axis=0))
    means=np.abs(main).mean(axis=0)
    mat=np.asarray(imports)
    ref_rank=np.argsort(-means)
    rho=[]
    for v in mat:
        r=spearmanr(means,v).statistic
        if np.isfinite(r): rho.append(float(r))
    order=np.argsort(means)[::-1]
    with (RESULTS/f'shap_bootstrap_{model_name}.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['feature','SHAP_abs_media','bootstrap_ci2_5','bootstrap_ci97_5','top3_frecuencia'])
        for j in order:
            writer.writerow([FEATURES[j],round(means[j],6),round(float(np.percentile(mat[:,j],2.5)),6),
                             round(float(np.percentile(mat[:,j],97.5)),6),
                             round(float(np.mean([j in np.argsort(-row)[:3] for row in mat])),4)])
    k=min(9,len(FEATURES)); sel=order[:k][::-1]
    err_lo=means[sel]-np.percentile(mat[:,sel],2.5,axis=0)
    err_hi=np.percentile(mat[:,sel],97.5,axis=0)-means[sel]
    err_lo=np.maximum(err_lo,0);err_hi=np.maximum(err_hi,0)
    fig,ax=plt.subplots(figsize=(7.8,5))
    ax.barh(range(k),means[sel],color='#2463a6')
    # Los IC aquí describen importancia de cada bootstrap, no son IC estadísticamente calibrados.
    for ix,j in enumerate(sel):
        ax.plot([np.percentile(mat[:,j],2.5),np.percentile(mat[:,j],97.5)],[ix,ix],color='#b45309',lw=2.0)
    ax.set_yticks(range(k),[FEATURES[j].replace('_',' ') for j in sel],fontsize=8)
    ax.set_xlabel('Media |SHAP| sobre probabilidad de alerta')
    ax.set_title('Importancia SHAP y variabilidad por bootstrap')
    fig.tight_layout();fig.savefig(FIG/f'shap_estabilidad_{model_name}.png',dpi=180);plt.close(fig)
    return {'method':'TreeExplainer interventional / probability','n_bootstrap':int(len(mat)),
            'eval_sample':int(len(x_eval)), 'mean_spearman_rank':float(np.mean(rho)) if rho else None,
            'top5':[{'feature':FEATURES[j],'mean_abs_shap':float(means[j]),
                    'top3_frequency':float(np.mean([j in np.argsort(-row)[:3] for row in mat]))} for j in order[:5]]}

def bootstrap_difference(y,model_p,baseline_p,threshold,iterations=1500):
    rng=np.random.default_rng(RNG_SEED+1);n=len(y);diff=[]
    for i in range(iterations):
        ids=rng.integers(0,n,n)
        diff.append(f1_score(y[ids],model_p[ids]>=threshold,average='macro',zero_division=0)-
                    f1_score(y[ids],baseline_p[ids]>=.5,average='macro',zero_division=0))
    return [float(np.percentile(diff,2.5)),float(np.percentile(diff,97.5))]

def main(fast=False):
    for d in [DATA,RESULTS,FIG,MODELS]: d.mkdir(exist_ok=True,parents=True)
    raw=DATA/'mediciones_10min.csv'; daily=DATA/'datos_diarios.csv'
    if not raw.exists(): raise FileNotFoundError('Primero convertir XLSX con src/convert_xlsx.py')
    data_info=prepare(raw,daily)
    dates,x,y,extra=load_daily(daily)
    n=len(y); i1=int(n*.60); i2=int(n*.80)
    ix_train=np.arange(i1);ix_cal=np.arange(i1,i2);ix_test=np.arange(i2,n)
    x_train,y_train=x[ix_train],y[ix_train]
    x_cal,y_cal=x[ix_cal],y[ix_cal]
    x_test,y_test=x[ix_test],y[ix_test]
    if len(set(y_train))!=2 or len(set(y_cal))!=2 or len(set(y_test))!=2:
        raise RuntimeError('Particiones temporales sin ambas clases: reconsiderar protocolo')
    print('REGISTROS:',data_info)
    print('Train',len(y_train),int(sum(y_train)),dates[0],dates[i1-1]);
    print('Cal  ',len(y_cal),int(sum(y_cal)),dates[i1],dates[i2-1]);
    print('Test ',len(y_test),int(sum(y_test)),dates[i2],dates[-1]);
    cross=StratifiedKFold(n_splits=3,shuffle=True,random_state=RNG_SEED)
    models={
     'logistica': (Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),
                  ('model',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RNG_SEED))]),
                  {'model__C':[.1,1.,10.]}),
     'arbol': (Pipeline([('imputer',SimpleImputer(strategy='median')),
                  ('model',DecisionTreeClassifier(class_weight='balanced',random_state=RNG_SEED))]),
                  {'model__max_depth':[2,3,4], 'model__min_samples_leaf':[5,12]}),
     'bosque': (Pipeline([('imputer',SimpleImputer(strategy='median')),
                  ('model',RandomForestClassifier(n_estimators=100 if fast else 180,
                         class_weight='balanced_subsample',random_state=RNG_SEED,n_jobs=-1))]),
                  {'model__min_samples_leaf':[2,5], 'model__max_depth':[4,None]})
    }
    fitted={}; metrics={}; splits={}
    dummy=Pipeline([('imputer',SimpleImputer(strategy='median')),
                    ('model',DummyClassifier(strategy='most_frequent'))]).fit(x_train,y_train)
    bp=probs(dummy,x_test)
    metrics['mayoria']=score(y_test,bp)
    for name,(model,params) in models.items():
        print('Entrenando:',name,flush=True)
        grid=GridSearchCV(model,params,cv=cross,scoring='average_precision',n_jobs=1,refit=True)
        grid.fit(x_train,y_train)
        best=grid.best_estimator_
        thr,cv_f2=choose_threshold_cv(best,x_train,y_train)
        fitted[name]=best
        p=probs(best,x_test)
        m=score(y_test,p,thr)
        m['tuning_ap_cv']=float(grid.best_score_)
        m['cv_f2_threshold']=cv_f2
        m['best_params']={k:(v.item() if hasattr(v,'item') else v) for k,v in grid.best_params_.items()}
        metrics[name]=m
        print(name,'F1 macro',round(m['f1_macro'],3),'recall_alerta',round(m['recall_alerta'],3),'pred_alertas',int((p>=thr).sum()),'params',m['best_params'],flush=True)
        joblib.dump(best,MODELS/(name+'.joblib'))
    # Elegimos RF como modelo analítico objetivo a priori (no por test); el árbol aporta referencia interpretable.
    chosen='bosque'; m=metrics[chosen]; pt=probs(fitted[chosen],x_test)
    pc=probs(fitted[chosen],x_cal)
    q=conformal_quantile(y_cal,pc)
    conformal=conf_summary(y_test,pt,q)
    print('CONFORMAL',q,conformal,flush=True)
    plot_conf(y_test,pt,m['threshold'],FIG/'matriz_absoluta.png','Matriz de confusión: conjunto de prueba')
    plot_conf(y_test,pt,m['threshold'],FIG/'matriz_normalizada.png','Matriz normalizada por clase real',True)
    shap_summary={
        'bosque':shap_stability(fitted['bosque'],x_train,y_train,x_test,'bosque',fast=fast),
        'arbol':shap_stability(fitted['arbol'],x_train,y_train,x_test,'arbol',fast=fast)
    }
    print('SHAP',shap_summary,flush=True)
    # Comparativa de métricas desde una única prueba intocable
    fig,ax=plt.subplots(figsize=(7,3.6))
    keys=list(metrics); pos=np.arange(len(keys));width=.25
    for i,(key,label) in enumerate([('f1_macro','F1 macro'),('recall_alerta','Recall alertas'),('balanced_accuracy','Exactitud balanceada')]):
        ax.bar(pos+(i-1)*width,[metrics[k][key] for k in keys],width,label=label)
    ax.set_xticks(pos,[{'mayoria':'Mayoría','logistica':'Logística','arbol':'Árbol','bosque':'Bosque'}[x] for x in keys])
    ax.set_ylim(0,1.1);ax.set_ylabel('Valor en prueba');ax.legend(fontsize=8,ncol=3,loc='upper center')
    fig.tight_layout();fig.savefig(FIG/'comparacion_modelos.png',dpi=180);plt.close(fig)
    results={'dataset':data_info,'year':2018,'period_start':dates[0],'period_end':dates[-1],
     'pm25_threshold':THRESHOLD_PM25,'features':FEATURES,'seed':RNG_SEED,
     'split':{'method':'cronológico','train':{'n':len(ix_train),'positive':int(sum(y_train)),'dates':[dates[0],dates[i1-1]]},
              'cal':{'n':len(ix_cal),'positive':int(sum(y_cal)),'dates':[dates[i1],dates[i2-1]]},
              'test':{'n':len(ix_test),'positive':int(sum(y_test)),'dates':[dates[i2],dates[-1]]}},
     'metrics':metrics,'selected_model':chosen,'conformal':{'q':q,'alpha':ALPHA,'test':conformal},
     'shap':shap_summary,'uncertainty':{'f1_macro_diff_vs_majority_ci95':bootstrap_difference(y_test,pt,bp,m['threshold'])},
     'versions':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__}}
    (RESULTS/'metricas.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    (MODELS/'config.json').write_text(json.dumps({'features':FEATURES,'threshold':m['threshold'],'conformal_q':q,
        'threshold_pm25':THRESHOLD_PM25,'classes':['Normal','Alerta'], 'seed':RNG_SEED},indent=2,ensure_ascii=False),encoding='utf-8')
    with (RESULTS/'predicciones_prueba.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['fecha','pm25_media','clase_real','p_alerta','clase_predicha','conformal_normal','conformal_alerta'])
        sets=conformal_sets(pt,q)
        for idx,real,p,pred_set in zip(ix_test,y_test,pt,sets):
            w.writerow([dates[idx],extra[idx]['pm25_media'],real,round(float(p),6),int(p>=m['threshold']),int(pred_set[0]),int(pred_set[1])])
    print('EXPERIMENTO COMPLETADO en',ROOT)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fast',action='store_true');args=parser.parse_args()
    main(args.fast)
