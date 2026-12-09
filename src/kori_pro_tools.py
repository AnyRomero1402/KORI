"""Herramientas de auditoría y trazabilidad; no modifican V1/V2."""
import json, hashlib, tempfile, uuid, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import gradio as gr
from scipy.stats import spearmanr
from sklearn.base import clone
from run_experiment import ROOT, probs
from prepare_data import FEATURES

DESCRIPTIONS=['Ozono: contaminante secundario','CO: indicador potencial de combustión','NO₂: emisiones y química atmosférica','SO₂: precursor de sulfatos','Temperatura: condiciones térmicas y dispersión','Humedad: crecimiento higroscópico de aerosoles','Punto de rocío: humedad atmosférica','Presión: régimen meteorológico','Radiación: química fotoquímica y mezcla','Precipitación: deposición húmeda','Velocidad del viento: transporte y dispersión','Dirección del viento: componente seno','Dirección del viento: componente coseno']

def profile(d):
    if d is None: raise gr.Error('Cargue datos primero.')
    a=int(.6*len(d)); rows=[]
    for f in FEATURES:
        v=d[f]; train=v.iloc[:a]; rows.append([f,int(v.isna().sum()),round(100*v.isna().mean(),2),*map(lambda z:round(float(z),3),[v.min(),v.quantile(.25),v.median(),v.quantile(.75),v.max(),v.mean(),v.std(),train.median()])])
    return rows

def save_experiment(s):
    if s is None: raise gr.Error('Entrene primero.')
    root=ROOT/'experiments'; root.mkdir(exist_ok=True)
    rep=dict(s['report']); rep['id']=uuid.uuid4().hex[:12]; rep['timestamp_utc']=datetime.now(timezone.utc).isoformat(); rep['python']=platform.python_version(); rep['data_sha256']=hashlib.sha256(np.ascontiguousarray(s['x']).tobytes()+np.ascontiguousarray(s['y']).tobytes()).hexdigest(); rep['quantiles']={k:s[k] for k in ['q','q0','q1']};
    from importlib.metadata import version
    rep['versions']={k:version(k) for k in ['numpy','scikit-learn','pandas','shap','gradio']}; p=root/(rep['id']+'.json'); p.write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf8'); return str(p)

def history():
    rows=[]
    for p in sorted((ROOT/'experiments').glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        r=json.loads(p.read_text(encoding='utf8')); rows.append([r['id'],r['timestamp_utc'],r['model'],r['threshold'],r['metrics']['f1_macro'],r['metrics']['recall_alerta']])
    return rows

def scenario(s,feature,value):
    if s is None: raise gr.Error('Entrene primero.')
    if feature not in s['features']: raise gr.Error('La variable no pertenece al modelo entrenado.')
    if value is None or not np.isfinite(value): raise gr.Error('Ingrese un valor numérico finito.')
    if feature.startswith('direccion_viento_'): raise gr.Error('Use otra variable: seno y coseno deben cambiar conjuntamente.')
    x=s['x'][s['b']:s['b']+1].copy(); z=x.copy(); j=s['features'].index(feature); z[0,j]=value
    p=probs(s['est'],np.concatenate([x,z])); t=s['report']['threshold']; lo=np.nanmin(s['x'][:s['a']],0); hi=np.nanmax(s['x'][:s['a']],0)
    import plotly.graph_objects as go
    fig=go.Figure(go.Bar(x=['Caso original','Escenario modificado'],y=p,marker_color=['#60a5fa','#34d399'],text=[f'{v:.1%}' for v in p],textposition='outside'));fig.add_hline(y=t,line_dash='dash',annotation_text='Umbral');fig.update_layout(template='plotly_dark',yaxis=dict(range=[0,1.12],tickformat='.0%'),title='Sensibilidad del modelo (no causal)')
    rows=[]
    for name,a,v in zip(['Original','Modificado'],[x[0],z[0]],p):
        cl='Alerta' if v>=t else 'Normal'; sets=[k for k,ok in [('Normal',v<=s['q']),('Alerta',1-v<=s['q'])] if ok]; reasons=[]
        if np.isnan(a).any(): reasons.append('Imputación')
        if ((a<lo)|(a>hi)).any(): reasons.append('Fuera del rango observado')
        if cl=='Alerta' or sets!=[cl]: reasons.append('Revisión de riesgo/incertidumbre')
        rows.append([name,float(a[j]) if np.isfinite(a[j]) else None,float(v),cl,', '.join(sets) or 'Vacío','; '.join(reasons) or 'Consistente; no garantía'])
    return fig,rows

def bootstrap(s,n):
    if s is None: raise gr.Error('Entrene primero.')
    import plotly.graph_objects as go
    import kori_shap as KS
    n=int(n); a=s['a']; x=s['x']; y=s['y']; fs=s['features']; rng=np.random.default_rng(s['report']['seed']); bg=x[rng.choice(a,min(8,a),replace=False)]; ev=x[s['b']:s['b']+3]; fixed=s['est'].named_steps['imp']; bg=fixed.transform(bg); ev=fixed.transform(ev)
    def importance(est):
        m=est.named_steps['model']
        if KS.is_tree(m): v,_=KS.tree_shap(m,est.named_steps['imp'].transform(x[s['b']:s['b']+28]),bg)
        else: v,_=KS.permutation_shap(lambda z:probs(est,np.asarray(z,float)),ev,bg,n_permutations=3,seed=s['report']['seed'])
        return np.abs(v).mean(0)
    ref=importance(s['est']); vals=[]; rho=[]
    for _ in range(n):
        idx=rng.integers(0,a,a)
        if len(np.unique(y[idx]))!=2 or np.isnan(x[idx]).all(0).any(): continue
        m=clone(s['est']).fit(x[idx],y[idx]); v=importance(m); vals.append(v); r=spearmanr(ref,v).statistic; rho.append(float(r) if np.isfinite(r) else None)
    if not vals: raise gr.Error('No hubo remuestreos válidos.')
    arr=np.asarray(vals); med=np.median(arr,0); low,high=np.percentile(arr,[2.5,97.5],axis=0); order=np.argsort(med); fig=go.Figure(go.Bar(y=np.array(fs)[order],x=med[order],orientation='h',error_x=dict(type='data',array=(high-med)[order],arrayminus=(med-low)[order])));fig.update_layout(template='plotly_dark',title='SHAP: mediana y percentiles bootstrap',xaxis_title='Media absoluta SHAP'); rr=[r for r in rho if r is not None]; return f'{len(vals)}/{n} remuestreos válidos; Spearman medio: {np.mean(rr):.3f}' if rr else 'Spearman indefinido',fig,[[f,float(m),float(l),float(h)] for f,m,l,h in zip(fs,med,low,high)]

def report_pdf(s, rows):
    if s is None or rows is None or len(rows)==0: raise gr.Error('Genere predicciones primero.')
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt
    p=Path(tempfile.mkdtemp())/'Ficha_KORI.pdf'; r=s['report']; data=rows.values.tolist() if hasattr(rows,'values') else rows
    with PdfPages(p) as pdf:
        for start in range(0,len(data),8):
            fig=plt.figure(figsize=(8.27,11.69)); fig.text(.07,.94,'KORI-XER | Ficha de revisión',fontsize=20,weight='bold',color='#164e63'); fig.text(.07,.90,'Universidad del Azuay · Anaela Romero / Karol Rendón',fontsize=10); fig.text(.07,.85,f"Modelo: {r['model']} | Umbral: {r['threshold']:.2f} | Cobertura objetivo: {r['coverage_target']:.0%}",fontsize=11); fig.text(.07,.81,'Clasificación contemporánea. Prototipo, no alerta oficial.',fontsize=10); y=.75
            for row in data[start:start+8]:
                fig.text(.07,y,f'{row[0]}  |  P(Alerta)={float(row[1]):.1%}  |  {row[2]}',fontsize=11,weight='bold');fig.text(.07,y-.027,f'Global: {row[3]} | Mondrian: {row[4]} | {row[5]}',fontsize=9); y-=.08
            fig.text(.07,.06,'Cobertura empírica no equivale a garantía futura. SHAP no implica causalidad.',fontsize=9); pdf.savefig(fig);plt.close(fig)
    return str(p)

def add_tools(data,state):
    with gr.Tab('5 · Auditoría y escenarios'):
        gr.Markdown('### Sensibilidad y calidad de datos\nEl escenario parte del primer caso de prueba y modifica una sola variable. No es una intervención causal.')
        with gr.Row(): f=gr.Dropdown(FEATURES,value=FEATURES[0],label='Variable'); v=gr.Number(label='Nuevo valor (unidad del archivo)')
        btn=gr.Button('Comparar escenarios',variant='primary'); graph=gr.Plot(); table=gr.Dataframe(headers=['Caso','Valor','P alerta','Clase','Conjunto global','Revisión'],interactive=False);btn.click(scenario,[state,f,v],[graph,table]);
        gr.Markdown('### Perfil de datos y medianas de imputación'); p=gr.Dataframe(headers=['Variable','Faltantes','%','Mín','Q1','Mediana','Q3','Máx','Media','DE','Mediana train'],interactive=False);gr.Button('Calcular perfil').click(profile,data,p)
    with gr.Tab('6 · Estabilidad configurable'):
        gr.Markdown('Bootstrap de reentrenamientos con 3 casos y referencia común de hasta 8 observaciones. Exploratorio; los intervalos son descriptivos. TabPFN en CPU puede tardar considerablemente.')
        n=gr.Slider(2,15,value=5,step=1,label='Repeticiones'); b=gr.Button('Ejecutar bootstrap SHAP',variant='primary'); txt=gr.Markdown(); fig=gr.Plot(); tbl=gr.Dataframe(headers=['Variable','Mediana','P2.5','P97.5'],interactive=False);b.click(bootstrap,[state,n],[txt,fig,tbl])
    with gr.Tab('7 · Historial y diccionario'):
        file=gr.File(label='Registro del experimento'); tbl=gr.Dataframe(headers=['ID','Fecha UTC','Modelo','Umbral','F1 macro','Recall alerta'],interactive=False);gr.Button('Guardar configuración y métricas').click(save_experiment,state,file);gr.Button('Actualizar historial').click(history,None,tbl)
        gr.Markdown('### Diccionario semántico\nUnidades pendientes de confirmación con la fuente. Interpretaciones generales, no causales; ver literatura del artículo.')
        gr.Dataframe(value=[[f,d,'No verificada' if 'direccion_viento' not in f else 'Adimensional'] for f,d in zip(FEATURES,DESCRIPTIONS)],headers=['Característica','Descripción ambiental','Unidad'],interactive=False)
