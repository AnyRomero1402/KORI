"""Validación TabPFN opcional, nunca sustituye los resultados realmente ejecutados.
Instalar: pip install tabpfn ; preparar acceso a los pesos oficiales del modelo.
Ejecutar: python src/tabpfn_optional.py [--shap] [--bootstrap 5]
"""
import argparse,sys,json
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_data import FEATURES,load_daily
from run_experiment import ROOT,RESULTS,FIG,ALPHA,score,probs,conformal_quantile,conf_summary,RNG_SEED

def fit_tabpfn(x,y):
    from tabpfn import TabPFNClassifier
    model=TabPFNClassifier(device='cpu')
    model.fit(x,y)
    return model

def main(use_shap=False, n_bootstrap=0):
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as e:
        raise SystemExit('TabPFN no está instalado. Ejecuta pip install tabpfn (requiere acceso a pesos oficiales).') from e
    dates,x,y,_=load_daily(ROOT/'data'/'datos_diarios.csv')
    n=len(y);i1=int(n*.6);i2=int(n*.8)
    imp=SimpleImputer(strategy='median').fit(x[:i1])
    xtr=imp.transform(x[:i1]);xcal=imp.transform(x[i1:i2]);xt=imp.transform(x[i2:])
    clf=fit_tabpfn(xtr,y[:i1])
    pc=clf.predict_proba(xcal)[:,1];pt=clf.predict_proba(xt)[:,1]
    q=conformal_quantile(y[i1:i2],pc)
    report={'tabpfn_real_execution':True,'model_version':getattr(sys.modules['tabpfn'],'__version__','no_disponible'),
            'metrics':score(y[i2:],pt,threshold=.5),'conformal_quantile':q,
            'conformal_test':conf_summary(y[i2:],pt,q),'seed':RNG_SEED,
            'params':'TabPFNClassifier(device=cpu), valores predeterminados de la versión registrada'}
    if use_shap:
        import shap
        rng=np.random.default_rng(RNG_SEED)
        bg=xtr[rng.choice(len(xtr),min(18,len(xtr)),replace=False)]
        eval_x=xt[:min(5,len(xt))]
        fn=lambda xx: clf.predict_proba(np.asarray(xx,dtype=float))[:,1]
        explainer=shap.Explainer(fn,bg,algorithm='permutation')
        values=np.asarray(explainer(eval_x,max_evals=2*len(FEATURES)+1).values)
        means=np.abs(values).mean(axis=0)
        series=[means];rankcorr=[]
        for i in range(n_bootstrap):
            ids=rng.integers(0,i1,i1)
            if len(set(y[ids]))<2:continue
            model=fit_tabpfn(xtr[ids],y[ids])
            fn_boot=lambda xx,m=model:m.predict_proba(np.asarray(xx,dtype=float))[:,1]
            exp=shap.Explainer(fn_boot,bg,algorithm='permutation')
            val=np.asarray(exp(eval_x,max_evals=2*len(FEATURES)+1).values)
            series.append(np.abs(val).mean(axis=0))
        from scipy.stats import spearmanr
        for v in series[1:]:
            s=spearmanr(means,v).statistic
            if np.isfinite(s):rankcorr.append(float(s))
        order=np.argsort(-means);fig,ax=plt.subplots(figsize=(8,5))
        ix=order[:9][::-1];ax.barh(range(len(ix)),means[ix])
        ax.set_yticks(range(len(ix)),[FEATURES[j] for j in ix],fontsize=8)
        ax.set_title('SHAP TabPFN (permutaciones), casos de prueba')
        fig.tight_layout();fig.savefig(FIG/'shap_tabpfn.png',dpi=180);plt.close(fig)
        report['shap']={'method':'PermutationExplainer','n_bootstrap':len(series)-1,
                        'spearman_mean':float(np.mean(rankcorr)) if rankcorr else None,
                        'feature_ranks':[FEATURES[j] for j in order]}
    (RESULTS/'tabpfn_metricas.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shap',action='store_true');p.add_argument('--bootstrap',type=int,default=5)
    args=p.parse_args();main(args.shap,args.bootstrap)
