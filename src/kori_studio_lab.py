"""Lógica del laboratorio IA12: lectura de datos, entrenamiento, evaluación y SHAP.

No tiene interfaz propia: la única aplicación es app_kori_desktop.py, que importa
estas funciones. No modifica los artefactos publicados V1/V2.
Estilo de las figuras: todo color y tipografía viene de kori_theme (sin HEX propios).
"""
import json, tempfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib as mpl
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve, roc_curve, auc
from sklearn.base import clone
from prepare_data import FEATURES, prepare
import kori_figs as KF
from convert_xlsx import convert
from run_experiment import ROOT, score, probs
from evaluacion_avanzada import quantile, coverage, threshold
from kori_theme import (T, RISK, SERIES, PLOTLY_DIV, label, style_plotly, style_mpl,
                        threshold_line, recolor_shap_bars)

DAILY=ROOT/'data'/'datos_diarios.csv'
NAMES=['Regresión logística','Árbol de decisión','Random Forest','TabPFN','Random Forest del artículo (V1)']
ARTICLE=NAMES[4]
import importlib.util
HAS_TABPFN=importlib.util.find_spec('tabpfn') is not None  # opcional: PyTorch, más de 1 GB  # carga models/bosque.joblib: mismo modelo, variables y umbral que el artículo
FOREST=(NAMES[2],ARTICLE)

def article_model():
    """Bosque ya entrenado del experimento V1, con los pasos renombrados como en la app."""
    import joblib
    path=ROOT/'models'/'bosque.joblib'; cfg_path=ROOT/'models'/'config.json'
    if not path.exists() or not cfg_path.exists(): raise gr.Error('Faltan models/bosque.joblib o models/config.json. Ejecute src/run_experiment.py.')
    cfg=json.loads(cfg_path.read_text(encoding='utf-8')); m=joblib.load(path)
    est=Pipeline([('imp',m.named_steps['imputer']),('model',m.named_steps['model'])])
    return est,cfg

def _progress(progress,value,desc):
    if progress is not None: progress(value,desc=desc)

def read_data(path=None):
    path=Path(path or DAILY)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        if path.suffix.lower()=='.xlsx':
            convert(path,tmp/'raw.csv'); prepare(tmp/'raw.csv',tmp/'daily.csv'); d=pd.read_csv(tmp/'daily.csv')
        else:
            d=pd.read_csv(path)
            if 'fecha_hora' in d.columns:
                prepare(path,tmp/'daily.csv'); d=pd.read_csv(tmp/'daily.csv')
    needed={'fecha','pm25_media',*FEATURES}
    if not needed.issubset(d.columns): raise ValueError('Faltan columnas: '+', '.join(sorted(needed-set(d.columns))))
    d=d[['fecha','pm25_media',*FEATURES]].copy()
    d['fecha']=pd.to_datetime(d.fecha,errors='raise').dt.normalize()
    if d.fecha.duplicated().any(): raise ValueError('Fechas diarias duplicadas.')
    for c in ['pm25_media',*FEATURES]: d[c]=pd.to_numeric(d[c],errors='raise')
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=['pm25_media']).sort_values('fecha').reset_index(drop=True)
    if (d.pm25_media<0).any(): raise ValueError('PM2.5 negativa.')
    d['alerta']=(d.pm25_media>15).astype(int)
    if len(d)<30: raise ValueError('Se requieren al menos 30 días válidos.')
    return d

def figure(fn,figsize=None):
    """Figura Matplotlib con el tamaño de rcParams (7.2×3.6 in) salvo que se indique otro."""
    fig,ax=plt.subplots(figsize=figsize); fn(ax); style_mpl(fig); fig.tight_layout(); plt.close(fig); return fig

def _bands_mpl(ax,d,a,b):
    """Particiones temporales: banda + rótulo dentro de la gráfica (no solo en la leyenda)."""
    for x0,x1,color,text in [(d.fecha.iloc[a],d.fecha.iloc[b-1],T['accent_tint'],'Calibración'),(d.fecha.iloc[b],d.fecha.iloc[-1],T['band_test'],'Prueba')]:
        ax.axvspan(x0,x1,color=color,zorder=0,lw=0); ax.text(x0+(x1-x0)/2,.97,text,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=10,color=T['text_muted'])

def _bands_plotly(fig,d,a,b):
    for x0,x1,color,text in [(d.fecha.iloc[a],d.fecha.iloc[b-1],T['accent_tint'],'Calibración'),(d.fecha.iloc[b],d.fecha.iloc[-1],T['band_test'],'Prueba')]:
        # Rótulo aparte: Plotly 5.x calcula el centro de la anotación de add_vrect con sum(fechas),
        # que pandas 2 rechaza ("Addition/subtraction of integers ... with Timestamp").
        fig.add_vrect(x0=x0,x1=x1,fillcolor=color,opacity=1,line_width=0,layer='below')
        fig.add_annotation(x=x0+(x1-x0)/2,y=1,yref='paper',yanchor='top',text=text,showarrow=False,font=dict(size=12,color=T['text_muted']))
    return fig

def overview(path=None):
    d=read_data(path); a=int(.6*len(d)); b=int(.8*len(d)); n=len(d); k=int(d.alerta.sum())
    def timeline(ax):
        _bands_mpl(ax,d,a,b); ax.plot(d.fecha,d.pm25_media,lw=1,color=T['accent'],label='PM2.5 diaria'); ax.axhline(15,color=RISK['alto'][0],ls='--',lw=1.25); ax.text(1,15,' Umbral 15',transform=ax.get_yaxis_transform(),color=RISK['alto'][1],va='bottom',ha='right',fontsize=10); ax.set_ylabel('PM2.5 (unidades declaradas)')
    def corr(ax):
        z=d[FEATURES].corr(method='spearman'); im=ax.imshow(z,vmin=-1,vmax=1,cmap='kori_div'); ax.set_xticks(range(len(z)),[label(c) for c in z.columns],rotation=75,fontsize=7); ax.set_yticks(range(len(z)),[label(c) for c in z.index],fontsize=7); ax.grid(False); ax.figure.colorbar(im,ax=ax)
    def missing(ax):
        z=d[FEATURES].isna().mean().sort_values(); ax.barh([label(c) for c in z.index],z*100,color=T['accent']); ax.tick_params(axis='y',labelsize=7); ax.set_xlabel('% faltantes')
    def balance(ax):
        ax.barh(['Normal','Alerta'],[n-k,k],color=[RISK['bajo'][0],RISK['alto'][0]]); ax.set_xlabel('Días')
    def theme(fig,title,height=None): return style_plotly(fig.update_layout(title=title),height)
    t=go.Figure(go.Scatter(x=d.fecha,y=d.pm25_media,mode='lines',name='PM2.5 diaria',line=dict(color=T['accent'],width=1.4)))
    hi=d[d.pm25_media>15]; t.add_trace(go.Scatter(x=hi.fecha,y=hi.pm25_media,mode='markers',name='Días > umbral',marker=dict(color=RISK['alto'][0],size=5,symbol='diamond')))
    _bands_plotly(t,d,a,b); threshold_line(t,15,'Umbral 15'); t.update_yaxes(title='PM2.5 (unidades declaradas)')
    z=d[FEATURES].corr(method='spearman'); names=[label(c) for c in z.columns]
    cor=go.Figure(go.Heatmap(z=z.to_numpy(),x=names,y=names,zmin=-1,zmax=1,colorscale=PLOTLY_DIV,hovertemplate='%{x} / %{y}: %{z:.2f}<extra></extra>',colorbar=dict(title='ρ',thickness=12)))
    m=d[FEATURES].isna().mean().sort_values()*100; missing=go.Figure(go.Bar(x=m,y=[label(c) for c in m.index],orientation='h',marker_color=T['accent']));missing.update_xaxes(title='% faltantes')
    bal=go.Figure(go.Bar(y=['Normal','Alerta'],x=[n-k,k],orientation='h',marker_color=[RISK['bajo'][0],RISK['alto'][0]],text=[f'{n-k} ({(n-k)/n:.0%})',f'{k} ({k/n:.0%})'],textposition='auto',hoverinfo='skip')); bal.update_xaxes(title='Días')
    return d, f'**{len(d)} días · {d.alerta.sum()} alertas · {a} entrenamiento / {b-a} calibración / {len(d)-b} prueba.** CSV diario: se presupone control de calidad previo; Excel/CSV crudo: agregación original de IA12.',d.head(30).round(3).assign(fecha=lambda x:x.fecha.dt.strftime('%Y-%m-%d')),theme(t,'Serie temporal y particiones'),theme(cor,'Correlaciones de Spearman',460),theme(missing,'Datos faltantes por variable'),theme(bal,'Balance de clases',220)

def inspect_feature(d,f):
    if d is None: raise gr.Error('Cargue datos primero.')
    v=d[f].dropna(); hist=go.Figure(go.Histogram(x=v,nbinsx=20,marker=dict(color=T['accent'],line=dict(color=T['surface'],width=1)))); box=go.Figure(go.Box(x=v,boxpoints='outliers',marker_color=T['accent'],line_color=T['accent'],fillcolor=T['accent_tint'],name=''))
    for fig,title in [(hist,'Histograma'),(box,'Distribución y valores extremos')]: style_plotly(fig.update_layout(title=f'{title}: {label(f)}'),height=300)
    hist.update_yaxes(title='Días'); return hist,box

def estimator(name,trees,depth,c,seed):
    if name==NAMES[0]: return Pipeline([('imp',SimpleImputer()),('scale',StandardScaler()),('model',LogisticRegression(C=float(c),class_weight='balanced',max_iter=2000,random_state=seed))])
    if name==NAMES[1]: model=DecisionTreeClassifier(max_depth=int(depth),min_samples_leaf=5,class_weight='balanced',random_state=seed)
    elif name==NAMES[2]: model=RandomForestClassifier(n_estimators=int(trees),max_depth=int(depth),min_samples_leaf=2,class_weight='balanced_subsample',random_state=seed,n_jobs=2)
    else:
        if not HAS_TABPFN:
            raise gr.Error('TabPFN no está instalado (es opcional y pesa más de 1 GB). Sus resultados del artículo están en results/tabpfn_metricas.json. Para la demostración use Random Forest del artículo (V1).')
        try:
            from tabpfn import TabPFNClassifier
        except Exception as e:  # p. ej., Windows bloquea las DLL de PyTorch (Control inteligente de aplicaciones)
            raise gr.Error(f'TabPFN está instalado pero no se pudo cargar ({type(e).__name__}: {e}). Pruebe: python -c "import torch". Si dice que una directiva de Control de aplicaciones bloqueó el archivo, Windows está bloqueando PyTorch en este equipo.')
        import inspect
        kw={'device':'cpu'}
        if 'random_state' in inspect.signature(TabPFNClassifier).parameters: kw['random_state']=seed
        model=TabPFNClassifier(**kw)
    return Pipeline([('imp',SimpleImputer()),('model',model)])

def _tree(est,features):
    """Árbol con cajas teñidas por la clase mayoritaria del nodo (tinte de Bajo o Alerta)."""
    def draw(ax):
        model=est.named_steps['model']; ann=plot_tree(model,feature_names=[label(f) for f in features],class_names=['Normal','Alerta'],filled=False,fontsize=6,ax=ax,impurity=False)
        boxes=[a for a in ann if a.get_bbox_patch() is not None]
        for node,a in enumerate(boxes):
            lvl='alto' if np.argmax(model.tree_.value[node][0])==1 else 'bajo'; p=a.get_bbox_patch(); p.set_facecolor(RISK[lvl][2]); p.set_edgecolor(RISK[lvl][0]); a.set_color(T['text'])
        ax.grid(False)
    return figure(draw,figsize=(10,5.2))

def fit(d,features,name,trees,depth,c,seed,level,mode,manual,progress=None):
    if d is None or not features: raise gr.Error('Cargue datos y seleccione características.')
    if not set(features).issubset(FEATURES): raise gr.Error('Características inválidas.')
    if name==ARTICLE:
        est,cfg=article_model(); features=list(cfg['features'])
        if not set(features).issubset(d.columns): raise gr.Error('El archivo no tiene las 13 variables del artículo.')
    _progress(progress,.05,'Preparando particiones')
    seed=int(seed); x=d[features].to_numpy(float); y=d.alerta.to_numpy(int); a=int(.6*len(y)); b=int(.8*len(y)); alpha=1-float(level)/100
    if any(len(np.unique(z))!=2 for z in (y[:a],y[a:b],y[b:])): raise gr.Error('Cada partición necesita ambas clases. No se reordena el tiempo para forzarlas.')
    if np.isnan(x[:a]).all(axis=0).any(): raise gr.Error('Alguna característica no tiene datos en entrenamiento.')
    if name!=ARTICLE: est=estimator(name,trees,depth,c,seed); t=float(manual)
    else: t=float(cfg['threshold']); seed=int(cfg.get('seed',seed)); mode='Artículo'
    validation=None
    if mode=='F2 temporal':
        _progress(progress,.15,'Eligiendo umbral F2 con bloques de entrenamiento')
        vp=[]; vy=[]
        for i,j in [(a//4,a//2),(a//2,a)]:
            if len(set(y[:i]))==2 and len(set(y[i:j]))==2:
                m=clone(est).fit(x[:i],y[:i]); vp.extend(probs(m,x[i:j])); vy.extend(y[i:j]); del m
        if not vy: raise gr.Error('No hay bloques temporales con ambas clases. Use un umbral fijo predefinido.')
        t,validation=threshold(np.array(vy),np.array(vp))
    _progress(progress,.4,'Cargando el modelo entrenado del artículo' if name==ARTICLE else f'Ajustando {name}'+(' · en CPU puede tardar varios minutos' if name==NAMES[3] else ''))
    if name!=ARTICLE: est.fit(x[:a],y[:a])
    pc=probs(est,x[a:b]); pt=probs(est,x[b:]); yc=y[a:b]; yt=y[b:]; q=quantile(np.where(yc==1,1-pc,pc),alpha); q0=quantile(pc[yc==0],alpha); q1=quantile(1-pc[yc==1],alpha)
    _progress(progress,.8,'Calculando métricas y cobertura')
    m=score(yt,pt,t); base=score(yt,probs(DummyClassifier(strategy='most_frequent').fit(x[:a],y[:a]),x[b:]))
    report={'model':name,'features':features,'seed':seed,'params':{k:str(v) for k,v in est.get_params().items() if k.startswith('model__')},'split':[a,b-a,len(y)-b],'coverage_target':level/100,'threshold':t,'validation_f2':validation,'metrics':m,'baseline':base,'global':coverage(yt,pt,q,q),'mondrian':coverage(yt,pt,q0,q1),'status':'Interactivo exploratorio; no sustituye V1/V2'}
    state={'est':est,'x':x,'y':y,'a':a,'b':b,'report':report,'q':q,'q0':q0,'q1':q1,'features':features}
    cm=np.array(m['confusion'])
    tree=_tree(est,features) if name==NAMES[1] else None
    rows=[[lbl,*[round(z[k],4) for k in ['accuracy','f1_macro','precision_alerta','recall_alerta','f1_alerta']]] for lbl,z in [(name,m),('Mayoría',base)]]
    msg=(f'**Modelo del artículo cargado (models/bosque.joblib) · umbral {t:.2f} · {a}/{b-a}/{len(y)-b} días.** Con el mismo archivo de datos reproduce la matriz y la cobertura del artículo; no se reentrena.' if name==ARTICLE
         else f'**Entrenado realmente: {name} · umbral {t:.2f} · {a}/{b-a}/{len(y)-b} días.** Resultados exploratorios, no ajustar con prueba.')
    return state, msg,rows,KF.confusion(cm),KF.confusion(cm,True),KF.pr_curve(yt,pt),KF.roc(yt,pt),KF.model_vs_baseline(m,base,name),KF.coverage(report,level),tree,report

def shap_values(state,xe):
    """Aportes SHAP hacia P(Alerta) con src/kori_shap.py (NumPy, sin DLL de `shap`).
    Árboles: SHAP intervencional exacto (como TreeExplainer del artículo);
    otros modelos: permutaciones antitéticas con 12 referencias de entrenamiento."""
    import kori_shap as KS
    est=state['est']; imp=est.named_steps['imp']; model=est.named_steps['model']; x=state['x']; a=state['a']
    rng=np.random.default_rng(state['report']['seed']); xe=imp.transform(np.asarray(xe,float))
    if KS.is_tree(model):
        bg=imp.transform(x[:a]); bg=bg[rng.choice(len(bg),min(100,len(bg)),replace=False)]
        v,base=KS.tree_shap(model,xe,bg)
        return v,base,xe,'intervencional exacto para árboles'
    bg=imp.transform(x[rng.choice(a,min(a,12),replace=False)])
    v,base=KS.permutation_shap(lambda z:probs(est,np.asarray(z,float)),xe,bg,n_permutations=5,seed=state['report']['seed'])
    return v,base,xe,'por permutaciones'

def explain(state,n,progress=None):
    if state is None: raise gr.Error('Entrene un modelo primero.')
    s=state; fs=s['features']; b=s['b']; names=[label(f) for f in fs]
    slow=s['report']['model']==NAMES[3]
    k=min(int(n),10) if slow else int(n); xe=s['x'][b:b+k]
    _progress(progress,.15,f'Calculando SHAP para {len(xe)} casos de prueba')
    v,base,xi,method=shap_values(s,xe)
    _progress(progress,.8,'Dibujando gráficas SHAP')
    mean=np.abs(v).mean(0); top=np.argsort(mean)[::-1][:3]
    first=s['x'][b]
    msg=(f'**SHAP · {method} · {len(xe)} días de prueba.** No demuestra causalidad.'+(' TabPFN en CPU: máximo 10 casos.' if slow else '')
         +'\n\n**Lectura:** '+', '.join(f'{names[j]} ({mean[j]:.4f})' for j in top)
         +' son las variables con mayor aporte medio en los casos explicados.')
    return (msg,KF.shap_importance(names,mean),KF.shap_beeswarm(names,v,s['x'][b:b+k]),
            KF.shap_waterfall(names,v[0],base,first,f'Waterfall · primer día de prueba ({len(xe)} explicados)'))

def predict(state,path,*values):
    if state is None: raise gr.Error('Entrene un modelo primero.')
    fs=state['features']; est=state['est']; rep=state['report']
    if path: d=pd.read_csv(path); x=d[fs].apply(pd.to_numeric,errors='raise').to_numpy(float); ids=d['fecha'].astype(str).tolist() if 'fecha' in d else list(range(1,len(d)+1))
    else: x=np.array([[dict(zip(FEATURES,values))[f] if dict(zip(FEATURES,values))[f] is not None else np.nan for f in fs]],float); ids=['Manual']
    if not len(x) or len(x)>500 or np.isinf(x).any(): raise gr.Error('CSV vacío, >500 filas o infinitos.')
    p=probs(est,x); rows=[]; lo=np.nanmin(state['x'][:state['a']],axis=0); hi=np.nanmax(state['x'][:state['a']],axis=0)
    for i,v in enumerate(p):
        cl='Alerta' if v>=rep['threshold'] else 'Normal'; sets=[]
        for q0,q1 in [(state['q'],state['q']),(state['q0'],state['q1'])]: sets.append([k for k,ok in [('Normal',v<=q0),('Alerta',1-v<=q1)] if ok])
        warn=cl=='Alerta' or sets[0]!=[cl] or np.isnan(x[i]).any() or ((x[i]<lo)|(x[i]>hi)).any()
        rows.append([str(ids[i]),round(float(v),4),cl,', '.join(sets[0]) or 'Vacío',', '.join(sets[1]) or 'Vacío','Revisar' if warn else 'Consistente; no garantía'])
    out={'protocol':'KORI-XER: clasificación contemporánea, no alerta oficial; asociaciones no causales','experiment':rep,'predictions':rows}
    with tempfile.NamedTemporaryFile(mode='w',suffix='.json',encoding='utf-8',delete=False) as f: json.dump(out,f,ensure_ascii=False,indent=2); filename=f.name
    return rows,filename
