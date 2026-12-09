"""KORI-XER · laboratorio de sesión. No carga modelos ni métricas históricos.

Estilo visual: todo color, tipografía y plantilla de gráfica viene de kori_theme.
Este archivo no contiene valores HEX propios.
"""
from pathlib import Path
import hashlib, json, tempfile, uuid, platform, textwrap
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
import gradio as gr
import plotly.graph_objects as go
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from kori_theme import (T, RISK, SERIES, SHAP_POS, SHAP_NEG, HATCH_MPL, LABELS, label, risk_level,
                        PRINT, RISK_PRINT, SHAP_POS_PRINT, SHAP_NEG_PRINT, print_style,
                        gradio_theme, CSS, style_plotly, style_mpl, threshold_line, risk_marker, badge,
                        style_predictions, kpi, empty)
from kori_studio_lab import FEATURES, NAMES, FOREST, ARTICLE, HAS_TABPFN, overview, inspect_feature, fit, explain, shap_values
import kori_figs as KF
import kori_experimento as EX  # PerformanceVector y comparación de modelos (paso 02)
from kori_pro_tools import profile, bootstrap, scenario, DESCRIPTIONS
from run_experiment import ROOT, probs, score
from evaluacion_avanzada import interval
from sklearn.base import clone

STEPS=['01 Datos','02 Entrenar','03 Explicar','04 Predecir','05 Auditar']
# Unidad probable por la magnitud de los valores y la práctica de la red de Cuenca; el archivo no la declara.
UNITS={'o3_media':'µg/m³','co_media':'mg/m³ o ppm (por confirmar)','no2_media':'µg/m³','so2_media':'µg/m³','temperatura_media':'°C','humedad_media':'%','rocio_medio':'°C',
       'presion_media':'hPa','radiacion_media':'W/m²','precipitacion_acumulada':'mm','velocidad_viento_media':'m/s','direccion_viento_sin':'adimensional (−1 a 1)','direccion_viento_cos':'adimensional (−1 a 1)'}
PRED_HEADERS=['ID','Nivel','P(Alerta)','Clase','Global','Mondrian','Motivos de revisión']

def data_story(d):
    n=len(d); alerts=int(d.alerta.sum()); a=int(.6*n); b=int(.8*n); rates=d[FEATURES].isna().mean().sort_values(ascending=False); worst=rates.index[0]; vals=d.pm25_media
    return f"""### Lectura de tus datos
**{n} días** entre {d.fecha.min():%d/%m/%Y} y {d.fecha.max():%d/%m/%Y}. El objetivo es estimar si el PM2.5 diario supera 15 µg/m³ (guía diaria de la OMS); PM2.5 no entra como predictor. Datos de Cuenca, Ecuador, entregados por el docente.

- **Balance:** {alerts} alertas ({alerts/n:.1%}) y {n-alerts} días normales. Una exactitud alta puede ocultar alertas no detectadas.
- **PM2.5:** mediana {vals.median():.2f}, mínimo {vals.min():.2f} y máximo {vals.max():.2f} µg/m³.
- **Calidad:** {LABELS[worst]} presenta el mayor porcentaje de faltantes ({rates.iloc[0]:.1%}). La imputación del laboratorio utiliza la media de entrenamiento (no la mediana del conjunto completo).
- **Partición:** {a} días para aprender, {b-a} para calibrar incertidumbre y {n-b} para evaluar. Se conserva el orden cronológico.

**Siguiente paso:** abre 02 Entrenar para seleccionar el algoritmo."""

def model_story(r):
    m=r['metrics']; base=r['baseline']; tn,fp=m['confusion'][0];fn,tp=m['confusion'][1];g=r['global'];md=r['mondrian'];target=r['coverage_target'];delta=m['f1_macro']-base['f1_macro']; n=tn+fp+fn+tp
    return f"""### Interpretación de esta ejecución
**{r['model']}** · Umbral {r['threshold']:.0%} · {n} días de prueba

| Indicador | Modelo | Referencia mayoritaria |
|---|---:|---:|
| Exactitud | {m['accuracy']:.1%} | {base['accuracy']:.1%} |
| F1 macro | {m['f1_macro']:.3f} | {base['f1_macro']:.3f} |
| Recall de alerta | {m['recall_alerta']:.1%} | {base['recall_alerta']:.1%} |

**Decisiones:** {tn} normales correctamente clasificados, {tp} alertas detectadas, {fp} falsas alarmas y {fn} alertas omitidas. La diferencia de F1 macro frente a mayoría es {delta:+.3f}. No equivale a una prueba de superioridad estadística.

**Incertidumbre:** objetivo {target:.0%}; cobertura global observada {g['coverage']:.1%} (alertas {g['coverage_alerta']:.1%}); Mondrian {md['coverage']:.1%} (alertas {md['coverage_alerta']:.1%}, conjuntos ambiguos {md['ambiguous_rate']:.1%}). {'El método global alcanza el objetivo en esta prueba.' if g['coverage']>=target else 'El método global no alcanza el objetivo en esta prueba.'} La cobertura no es una garantía futura ni equivale al recall.

**Siguiente paso:** abre 03 Explicar para estudiar qué variables influyen. No ajustes los parámetros usando las métricas de prueba."""


def cards(d=None,s=None):
    if d is None:
        return '<div class="k-kpis">'+kpi('Días','—',dim=True)+kpi('Alertas reales','—',dim=True)+kpi('Variables','—',dim=True)+kpi('Modelo','Sin entrenar',dim=True)+'</div>'
    n=len(d); k=int(d.alerta.sum()); sel=len(s['features']) if s else len(FEATURES)
    short={ARTICLE:'RF artículo','Regresión logística':'Logística','Árbol de decisión':'Árbol'}
    model=kpi('Modelo',short.get(s['report']['model'],s['report']['model']),f"umbral {s['report']['threshold']:.0%}"+(' · modelo V1 cargado' if s['report']['model']==ARTICLE else '')) if s else kpi('Modelo','Sin entrenar',dim=True)
    return ('<div class="k-kpis">'+kpi('Días',n,f'{d.fecha.min():%d/%m/%Y} – {d.fecha.max():%d/%m/%Y}')
            +kpi('Alertas reales',k,f'{k/n:.0%} de los días',extra=badge('alto'))
            +kpi('Variables',f'{sel}/{len(FEATURES)}','seleccionadas')+model+'</div>')

def load(path):
    if not path: raise gr.Error('Seleccione primero un archivo Excel o CSV KORI.')
    try: return overview(path)
    except Exception as e: raise gr.Error(f'No se pudo cargar el dataset: {e}') from e

def train(d,*args,progress=None):
    out=fit(d,*args,progress=progress); s=out[0]; r=s['report']; r['id']=uuid.uuid4().hex[:12]; r['timestamp_utc']=datetime.now(timezone.utc).isoformat(); r['data_sha256']=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest(); r['quantiles']={k:s[k] for k in ('q','q0','q1')}; r['versions']={k:version(k) for k in ('numpy','pandas','scikit-learn','shap','gradio')}; r['python']=platform.python_version(); r['dates']=[str(d.fecha.min().date()),str(d.fecha.max().date())]; s['dates']=d.fecha.astype(str).tolist(); return out

def example(s):
    if s is None: raise gr.Error('Entrene primero.')
    # Primera observación de prueba; no valores inventados.
    x=s['x'][s['b']]; lookup=dict(zip(s['features'],x)); return [round(float(lookup[f]),4) if f in lookup and np.isfinite(lookup[f]) else None for f in FEATURES]

def predict(s,mode,path,*values):
    if s is None: raise gr.Error('Entrene un modelo antes de predecir.')
    fs=s['features']; r=s['report']
    try:
        if mode=='CSV diario':
            if not path: raise ValueError('Seleccione un CSV con características diarias.')
            d=pd.read_csv(path); missing=set(fs)-set(d.columns)
            if missing: raise ValueError('Faltan columnas: '+', '.join(sorted(missing))+'. Use datos agregados por día, no mediciones de 10 minutos.')
            x=d[fs].apply(pd.to_numeric,errors='raise').to_numpy(float); ids=d['fecha'].astype(str).tolist() if 'fecha' in d else [str(i+1) for i in range(len(d))]
        else:
            lookup=dict(zip(FEATURES,values)); x=np.array([[lookup[f] if lookup[f] is not None else np.nan for f in fs]],float); ids=['Manual']
        if not 1<=len(x)<=500 or np.isinf(x).any(): raise ValueError('Se requieren 1–500 filas y valores finitos (o campos vacíos).')
        if np.isnan(x).all(axis=1).any(): raise ValueError('Hay casos sin ninguna característica disponible.')
        for f in ['direccion_viento_sin','direccion_viento_cos']:
            if f in fs and (np.abs(x[:,fs.index(f)])>1+1e-9).any(): raise ValueError(f'{label(f)} debe estar entre -1 y 1.')
        if all(f in fs for f in ['direccion_viento_sin','direccion_viento_cos']):
            v=x[:,[fs.index('direccion_viento_sin'),fs.index('direccion_viento_cos')]]
            if (np.sum(v*v,axis=1)>1+1e-6).any(): raise ValueError('Seno y coseno diarios deben tener norma menor o igual a 1.')
    except Exception as e: raise gr.Error(str(e)) from e
    p=probs(s['est'],x); lo=np.nanmin(s['x'][:s['a']],axis=0); hi=np.nanmax(s['x'][:s['a']],axis=0); records=[]
    for ident,xx,pp in zip(ids,x,p):
        cl='Alerta' if pp>=r['threshold'] else 'Normal'; sets=[[k for k,ok in [('Normal',pp<=a),('Alerta',1-pp<=b)] if ok] for a,b in [(s['q'],s['q']),(s['q0'],s['q1'])]]; reasons=[]
        if cl=='Alerta': reasons.append('Alerta predicha')
        # El nivel sigue al conformal global (método del artículo). Mondrian se muestra en su
        # columna como referencia: con pocas alertas en calibración su cuantil de Alerta es 1
        # y siempre incluye Alerta, lo que marcaría todos los casos como Revisar.
        ss=sets[0]
        if len(ss)==2: reasons.append('Global: ambiguo')
        elif not ss: reasons.append('Global: vacío')
        elif ss!=[cl]: reasons.append('Global: discrepancia')
        missing=[f for f,v in zip(fs,xx) if np.isnan(v)]; outside=[f for f,v,l,h in zip(fs,xx,lo,hi) if v<l or v>h]
        if missing: reasons.append('Imputación: '+', '.join(missing))
        if outside: reasons.append('Fuera de rango: '+', '.join(outside))
        records.append(dict(id=str(ident),probability=float(pp),classification=cl,global_set=sets[0],mondrian_set=sets[1],reasons=reasons,inputs={f:float(v) if np.isfinite(v) else None for f,v in zip(fs,xx)}))
    bundle={'experiment':r,'prediction_id':uuid.uuid4().hex[:12],'created_utc':datetime.now(timezone.utc).isoformat(),'predictions':records,'shap':None,'input_mode':mode,'input_name':Path(path).name if mode=='CSV diario' else 'Manual','warning':'Clasificación contemporánea; no alerta oficial. Cobertura observada no garantiza cobertura futura. SHAP no implica causalidad.'}
    levels=[risk_level(z['classification'],z['reasons']) for z in records]
    rows=[[z['id'],RISK[l][3],z['probability'],z['classification'],', '.join(z['global_set']) or 'Vacío',', '.join(z['mondrian_set']) or 'Vacío','; '.join(z['reasons']) or 'Consistente; sin garantía'] for z,l in zip(records,levels)]
    table=style_predictions(pd.DataFrame(rows,columns=PRED_HEADERS))
    fig=KF.probability_bars([z['id'] for z in records],p,levels,risk_marker,r['threshold'])
    counts={l:levels.count(l) for l in ('alto','medio','bajo')}
    summary=(f'**{len(records)} casos · ejecución {r["id"]} · {r["model"]}**\n\n'+' '.join(badge(l,f'{RISK[l][3]} · {counts[l]}') for l in ('alto','medio','bajo'))
             +f'\n\nLa probabilidad estimada se compara con el umbral {r["threshold"]:.0%}. **Revisar** agrupa conjuntos conformes globales ambiguos, vacíos o discrepantes, imputaciones y valores fuera de rango. La columna Mondrian es informativa: con pocas alertas en calibración casi siempre incluye Alerta. **Bajo** significa consistente, no seguro. Selecciona un caso y calcula SHAP antes de exportar si deseas incluir su explicación.')
    return bundle,table,fig,write_json(bundle),summary,gr.update(choices=[(f'{i+1} · {z["id"]}',str(i+1)) for i,z in enumerate(records)],value='1')

def write_json(bundle):
    p=Path(tempfile.mkdtemp())/'Ficha_KORI.json';p.write_text(json.dumps(bundle,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');return str(p)

def local_shap(s,bundle,choice):
    if s is None or bundle is None or s['report']['id']!=bundle['experiment']['id']: raise gr.Error('Genere predicciones con el modelo actual.')
    i=int(choice)-1; row=bundle['predictions'][i]; fs=s['features']
    raw=np.array([[row['inputs'][f] if row['inputs'][f] is not None else np.nan for f in fs]],float)
    v,base,xi,method=shap_values(s,raw); v=v[0]
    bundle=dict(bundle); bundle['shap']={'case_index':i,'case_id':row['id'],'base_value':base,'values':dict(zip(fs,map(float,v))),'method':method,'background_n':min(100,s['a']) if 'árboles' in method else min(12,s['a'])}
    fig=KF.shap_waterfall([label(f) for f in fs],v,base,raw[0],f'SHAP local · {row["id"]} · P(Alerta) {row["probability"]:.1%}')
    return bundle,fig,write_json(bundle)

def _export_pdf(bundle):
    if bundle is None: raise gr.Error('Genere predicciones primero.')
    r=bundle['experiment']; records=bundle['predictions']; p=Path(tempfile.mkdtemp())/'Ficha_KORI.pdf'
    levels=[risk_level(z['classification'],z['reasons']) for z in records]
    def page(title,number):
        f=plt.figure(figsize=(8.27,11.69),facecolor=PRINT['surface']);f.text(.07,.95,'KORI-XER Studio',fontsize=21,weight='bold',color=PRINT['text']);f.text(.07,.922,'Universidad del Azuay · Anaela Romero · Karol Rendón',fontsize=9,color=PRINT['text_muted']);f.text(.07,.88,title,fontsize=15,weight='bold',color=PRINT['accent']);f.text(.07,.045,f'IA12 · {bundle["prediction_id"]} · Página {number} · Prototipo académico, sin alertas oficiales',fontsize=8,color=PRINT['text_muted']);return f
    with PdfPages(p) as pdf:
        f=page('Resumen de clasificación',1);f.text(.07,.83,f"Modelo: {r['model']} | Umbral: {r['threshold']:.2f} | Objetivo: {r['coverage_target']:.0%}",fontsize=11,color=PRINT['text']);f.text(.07,.80,f"{len(records)} casos · {levels.count('alto')} Alerta · {levels.count('medio')} Revisar · {levels.count('bajo')} Bajo",fontsize=12,weight='bold',color=PRINT['text']);ax=f.add_axes([.22,.36,.68,.38]); rr=records[:15]; ll=levels[:15]
        ax.barh(range(len(rr)),[z['probability'] for z in rr],color=[RISK_PRINT[l][0] for l in ll],hatch=[HATCH_MPL if l=='medio' else '' for l in ll]);ax.set_yticks(range(len(rr)),[str(z['id'])[:24] for z in rr],fontsize=8);ax.invert_yaxis();ax.axvline(r['threshold'],ls='--',lw=1.25,color=RISK_PRINT['alto'][0],zorder=3);ax.set_xlim(0,1);ax.set_xlabel('P(Alerta) · primeros 15 casos')
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=RISK_PRINT[l][0],hatch=HATCH_MPL if l=='medio' else '',label=RISK_PRINT[l][3]) for l in ('alto','medio','bajo')],loc='lower right',fontsize=8)
        f.text(.07,.28,'Trazabilidad',weight='bold',fontsize=12,color=PRINT['text']);f.text(.07,.25,f"Experimento: {r['id']} | Semilla: {r['seed']} | Partición: {r['split']}\nCobertura observada global: {r['global']['coverage']:.1%} | Mondrian: {r['mondrian']['coverage']:.1%}\nFuente de predicción: {bundle['input_name'][:65]}\nSHA-256 del dataset diario: {r['data_sha256']}",fontsize=9,va='top',color=PRINT['text_muted']);f.text(.07,.10,textwrap.fill(bundle['warning'],100),fontsize=9,color=PRINT['text']);pdf.savefig(f);plt.close(f)
        page_no=2
        for start in range(0,len(records),5):
            f=page('Resultados y motivos de revisión',page_no);y=.83
            for z,l in zip(records[start:start+5],levels[start:start+5]):
                f.text(.07,y,f"{z['id'][:35]} · {z['probability']:.1%} · {RISK_PRINT[l][3]}",fontsize=11,weight='bold',color=RISK_PRINT[l][1]);f.text(.07,y-.026,'Global: '+(', '.join(z['global_set']) or 'Vacío')+' | Mondrian: '+(', '.join(z['mondrian_set']) or 'Vacío'),fontsize=9,color=PRINT['text']);reason=textwrap.fill('; '.join(z['reasons']) or 'Consistente; sin garantía',95);f.text(.07,y-.05,reason,fontsize=8.5,va='top',color=PRINT['text_muted']);y-=.145
            pdf.savefig(f);plt.close(f);page_no+=1
        f=page('Explicabilidad y configuración',page_no); sh=bundle['shap'];
        if sh:
            v=sh['values']; keys=sorted(v,key=lambda k:abs(v[k]));ax=f.add_axes([.34,.49,.56,.32]);ax.barh([label(k) for k in keys],[v[k] for k in keys],color=[SHAP_POS_PRINT if v[k]>0 else SHAP_NEG_PRINT for k in keys]);ax.tick_params(axis='y',labelsize=8);ax.set_xlabel('Aporte SHAP a P(Alerta) · rojo hacia Alerta, verde hacia Normal');f.text(.07,.83,f"Caso {sh['case_id'][:35]} · {sh['method']} · referencia {sh['background_n']} filas",fontsize=9,color=PRINT['text_muted'])
        else: f.text(.07,.82,'No se calculó SHAP local para estas predicciones.',fontsize=11,color=PRINT['text_muted'])
        f.text(.07,.43,'Configuración y variables',fontsize=12,weight='bold',color=PRINT['text']); params='; '.join(f'{k.replace("model__","")}={v}' for k,v in r['params'].items());f.text(.07,.40,textwrap.fill(params[:1200],100),fontsize=8,va='top',color=PRINT['text_muted']);f.text(.07,.23,textwrap.fill(', '.join(r['features']),100),fontsize=9,va='top',color=PRINT['text']);f.text(.07,.11,'Interpretación asociativa, no causal. Unidades y procedencia deben verificarse.',fontsize=9,color=PRINT['text']);pdf.savefig(f);plt.close(f)
    return str(p)

def export_pdf(bundle):
    """La ficha se imprime: siempre en la paleta clara, aunque la interfaz sea oscura."""
    with print_style(): return _export_pdf(bundle)

def shap_guard(fn,*a,**k):
    """Muestra en pantalla la causa real si SHAP falla (versión, instalación o memoria)."""
    try: return fn(*a,**k)
    except gr.Error: raise
    except Exception as e:
        raise gr.Error(f'SHAP falló: {type(e).__name__}: {e}. Ejecute python src/diagnostico.py y envíe el resultado.') from e

def explain_session(s,n,progress=None):
    return shap_guard(explain,s,n,progress=progress)

def audit_experiment(s):
    if s is None: raise gr.Error('Entrene primero.')
    r=s['report']; a,b=s['a'],s['b']; x,y=s['x'],s['y']; yt=y[b:]; p=probs(s['est'],x[b:]); t=r['threshold']; rng=np.random.default_rng(r['seed']); majority=np.full(len(yt),int(np.bincount(y[:a]).argmax())); dates=pd.to_datetime(s['dates']); prior=dict(zip(dates,y)); persistence=np.array([prior.get(day-pd.Timedelta(days=1),0) for day in dates[b:]])
    base=score(yt,majority); per=score(yt,persistence); rows=[[k,*[round(v[z],4) for z in ['accuracy','f1_macro','recall_alerta']]] for k,v in [('Modelo actual',r['metrics']),('Mayoría',base),('Persistencia (día anterior; faltante → Normal)',per)]]
    ci=interval(yt,p,t,majority,block=min(7,len(yt))); msg=f"Bootstrap por bloques: {ci['valid_replicates']} remuestreos válidos; IC percentil 95% de la diferencia de F1 macro frente a mayoría: [{ci['percentile_95'][0]:+.3f}, {ci['percentile_95'][1]:+.3f}]. Exploratorio. Persistencia requiere conocer la etiqueta real del día anterior."
    return gr.update(value=rows,visible=True),msg

def spurious(s):
    if s is None: raise gr.Error('Entrene primero.')
    if s['report']['model'] not in FOREST: raise gr.Error('Seleccione y entrene Random Forest para este control.')
    a,b=s['a'],s['b']; x,y=s['x'],s['y']; rng=np.random.default_rng(s['report']['seed']); ztr=y[:a]+rng.normal(0,.05,a); zte=rng.choice(ztr,len(y)-b,replace=True); m=clone(s['est']).fit(np.column_stack([x[:a],ztr]),y[:a]); p=probs(m,np.column_stack([x[b:],zte])); aug=score(y[b:],p,s['report']['threshold']); clean=s['report']['metrics']; importance=float(m.named_steps['model'].feature_importances_[-1])
    # Control experimental: sin semántica de riesgo (modelo = serie 1, variante = serie de referencia).
    fig=go.Figure(go.Bar(x=['Sin proxy','Con proxy sintético'],y=[clean['f1_macro'],aug['f1_macro']],marker_color=[SERIES[0],SERIES[1]],text=[f"{clean['f1_macro']:.3f}",f"{aug['f1_macro']:.3f}"],textposition='outside'));fig.update_layout(title='Control sintético: F1 macro en prueba',yaxis=dict(range=[0,1.1]))
    return f'Importancia por impureza del proxy: {importance:.2%}. Proxy generado con etiquetas de entrenamiento; en prueba se muestrea independientemente de las etiquetas. Nunca se usa en el modelo operativo.',gr.update(value=style_plotly(fig,340),visible=True)

def save_run(s):
    if s is None: raise gr.Error('Entrene primero.')
    folder=ROOT/'experiments';folder.mkdir(exist_ok=True);p=folder/(s['report']['id']+'.json');p.write_text(json.dumps(s['report'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');return str(p)

# ------------------------------------------------------------------ interfaz ----
def _figs(*items):
    """Aplica el tema a cualquier figura que llegue a la interfaz (también de kori_pro_tools)."""
    out=[]
    for z in items:
        if isinstance(z,go.Figure): z=style_plotly(z)
        elif isinstance(z,mpl.figure.Figure): z=style_mpl(z)
        out.append(z)
    return out

def _scenario_view(s,f,v):
    fig,rows=scenario(s,f,v); lv=['alto' if r[3]=='Alerta' else ('medio' if r[5]!='Consistente; no garantía' else 'bajo') for r in rows]
    fig.update_traces(marker=risk_marker(lv),text=[f'{r[2]:.1%} · {RISK[l][3]}' for r,l in zip(rows,lv)])
    fig.layout.shapes=(); fig.layout.annotations=(); threshold_line(fig,s['report']['threshold'],f"Umbral {s['report']['threshold']:.0%}")
    fig.update_yaxes(range=[0,min(1,max(max(r[2] for r in rows)*1.4,s['report']['threshold']*1.8))],tickformat='.0%')
    rows=[[r[0],None if r[1] is None else round(r[1],3),f'{r[2]:.1%}',*r[3:]] for r in rows]
    return gr.update(value=style_plotly(fig,380),visible=True),gr.update(value=rows,visible=True)

def lock(text): return lambda:gr.update(interactive=False,value=text)
def unlock(text): return lambda:gr.update(interactive=True,value=text)
def chain(btn,busy,idle,fn,inputs,outputs,progress_on):
    """Bloquea el botón con el verbo en curso, ejecuta con un único indicador y lo libera (también si falla)."""
    ev=btn.click(lock(busy),None,btn,queue=False,show_progress='hidden')
    main=ev.then(fn,inputs,outputs,show_progress='full',show_progress_on=progress_on)
    # En Gradio 6 un gr.Error corta la cadena .then(): el botón se libera en ambos desenlaces.
    main.success(unlock(idle),None,btn,queue=False,show_progress='hidden')
    main.failure(unlock(idle),None,btn,queue=False,show_progress='hidden')
    return main

def help_box(text):
    with gr.Accordion('Cómo leer estas gráficas',open=False):
        gr.Markdown(text,elem_classes='k-help')

def build():
    with gr.Blocks(title='KORI-XER Studio | Laboratorio',fill_width=True) as app:
        gr.HTML('<div id="k-header"><span class="k-logo" aria-hidden="true">◆</span><h1>KORI-XER Studio</h1><p>Laboratorio de IA explicable para riesgo por PM2.5 · prototipo académico, sin alertas oficiales</p><span class="k-chip">IA12 · sesión local</span></div>')
        kpis=gr.HTML(cards())
        d=gr.State(None);s=gr.State(None);bundle=gr.State(None)
        with gr.Row(elem_id='workspace',equal_height=False):
            with gr.Column(scale=1,min_width=220,elem_id='k-steps'):
                gr.Markdown('### Pasos')
                nav=[];nav_state=[]
                for i,txt in enumerate(STEPS):
                    nav.append(gr.Button(txt,variant='secondary',elem_classes=['is-active'] if i==0 else [],interactive=i==0,size='md'))
                    nav_state.append(gr.Markdown('Sin datos' if i==0 else ('Carga datos primero' if i==1 else 'Entrena un modelo primero'),elem_classes='k-step-state'))
                gr.Markdown('Los resultados pertenecen a esta sesión. Cambiar el dataset invalida el modelo.',elem_classes='k-side-note')
                with gr.Accordion('Glosario rápido',open=False):
                    gr.Markdown('**F1 macro:** equilibrio entre clases.\n\n**Recall:** proporción de alertas detectadas.\n\n**SHAP:** aportes a la salida del modelo.\n\n**Conforme:** clases admitidas por el criterio de incertidumbre.',elem_classes='k-help')
            with gr.Column(scale=5,min_width=320):
                nexts=[]
                with gr.Tabs(selected=0,elem_id='worktabs') as tabs:
                    # ---------------------------------------------------- 01 Datos
                    with gr.Tab('01 Datos',id=0):
                        gr.Markdown('## Comprender el dataset\nImporta las mediciones ambientales y revisa su calidad antes de entrenar.',elem_classes='k-lead')
                        file=gr.File(file_types=['.xlsx','.csv'],type='filepath',label='Dataset KORI · Excel original o CSV diario con fecha, PM2.5 y las 13 variables',height=96,elem_classes='k-upload')
                        loadbtn=gr.Button('Cargar y analizar',variant='primary')
                        story=gr.Markdown(visible=False,elem_classes='k-result');status=gr.Markdown(elem_classes='k-help')
                        e1=gr.HTML(empty('Carga un dataset para ver la serie de PM2.5, las estadísticas y las visualizaciones.'))
                        with gr.Column(visible=False) as res1:
                            with gr.Tabs(elem_classes='k-subtabs'):
                                with gr.Tab('Resumen'):
                                    timeline=gr.Plot(show_label=False,label='Evolución de PM2.5 y periodos')
                                    with gr.Row(equal_height=True): balance=gr.Plot(show_label=False,label='Balance de clases');missplot=gr.Plot(show_label=False,label='Faltantes')
                                with gr.Tab('Estadísticas'):
                                    gr.Markdown('Como la vista *Statistics* de RapidMiner: perfil de cada variable y su distribución separada por clase.',elem_classes='k-help')
                                    prof=gr.Dataframe(headers=['Variable','Faltantes','%','Mín','Q1','Mediana','Q3','Máx','Media','DE','Mediana train (descriptiva)','Media train (imputación)'],interactive=False,label='Perfil estadístico por variable',
                                        column_widths=['230px','90px','70px']+['90px']*7+['190px','190px'],wrap=True)
                                    grid=gr.Plot(show_label=False,label='Distribución por clase')
                                    with gr.Row():
                                        feature=gr.Dropdown([(LABELS[f],f) for f in FEATURES],value=FEATURES[0],label='Ver una variable en detalle',scale=3)
                                    with gr.Row(equal_height=True): hist=gr.Plot(show_label=False,label='Frecuencia');box=gr.Plot(show_label=False,label='Mediana, cuartiles y extremos')
                                    fstory=gr.Markdown(elem_classes='k-help')
                                with gr.Tab('Visualizaciones'):
                                    gr.Markdown('Como la vista *Visualizations* de RapidMiner: elige el tipo de gráfico y las variables; se redibuja al cambiar cualquier opción.',elem_classes='k-help')
                                    vchoices=[('PM2.5 diaria (objetivo)','pm25_media')]+[(LABELS[f],f) for f in FEATURES]
                                    with gr.Row():
                                        vkind=gr.Dropdown(['Dispersión','Histograma','Caja por clase','Serie temporal'],value='Dispersión',label='Tipo de gráfico')
                                        vx=gr.Dropdown(vchoices,value='co_media',label='Variable (eje X)')
                                        vy=gr.Dropdown(vchoices,value='pm25_media',label='Eje Y (solo dispersión)')
                                        vcolor=gr.Radio(['Clase','Ninguno'],value='Clase',label='Color')
                                    vplot=gr.Plot(show_label=False,label='Visualización')
                                with gr.Tab('Correlaciones'):
                                    corr=gr.Plot(show_label=False,label='Asociación entre características')
                                with gr.Tab('Datos'):
                                    table=gr.Dataframe(interactive=False,label='Primeras 30 filas del dataset diario',column_widths=['120px']+['150px']*14)
                            help_box('**Serie:** valores diarios de PM2.5 en µg/m³; los rombos marcan los días sobre 15 (Alerta). Los huecos son días descartados por tener menos de 20 horas de medición. Las bandas marcan entrenamiento, calibración y prueba.\n\n**Estadísticas:** histograma de cada variable por clase (densidad). Si las dos clases se solapan, esa variable sola no separa las alertas.\n\n**Correlación de Spearman** (−1 a +1): asociación monotónica, no causalidad.\n\n**Caja:** mediana, cuartiles y extremos; los puntos aislados no son automáticamente errores.')
                        with gr.Row(elem_classes='k-next-row'): nexts.append(gr.Button('Carga datos para continuar',elem_classes='k-next',interactive=False))
                    # ---------------------------------------------------- 02 Entrenar
                    with gr.Tab('02 Entrenar',id=1):
                        gr.Markdown('## Configurar y evaluar un modelo\nEntrenamiento, calibración y prueba permanecen separados en orden cronológico.',elem_classes='k-lead')
                        fs=gr.CheckboxGroup([(LABELS[f],f) for f in FEATURES],value=FEATURES,label='Variables predictoras',info='PM2.5 queda excluida: es la variable que define la etiqueta.')
                        model=gr.Dropdown([n for n in NAMES if HAS_TABPFN or n!='TabPFN'],value=NAMES[2],label='Algoritmo',info='Logística: referencia lineal · Árbol: reglas legibles · Random Forest: conjunto de árboles · '+('TabPFN: modelo fundacional tabular (en CPU puede tardar) · ' if HAS_TABPFN else 'TabPFN no está instalado (opcional; sus resultados están en results/tabpfn_metricas.json) · ')+'Random Forest del artículo: carga el modelo ya entrenado (umbral 0.20) para reproducir las cifras del artículo.')
                        with gr.Row():
                            trees=gr.Slider(50,300,value=180,step=10,label='Árboles',info='Más árboles = más estable y más lento.')
                            depth=gr.Slider(2,12,value=4,step=1,label='Profundidad',info='Controla la complejidad.')
                            c=gr.Dropdown([.01,.1,1.,10.],value=.1,label='Regularización C',info='Menor C = modelo más simple.',visible=False)
                        with gr.Row():
                            seed=gr.Number(value=42,precision=0,label='Semilla',info='Permite repetir la ejecución.')
                            level=gr.Slider(80,99,value=90,step=1,label='Cobertura objetivo %',info='No es un porcentaje de aciertos.')
                            mode=gr.Radio(['F2 temporal','Fijo'],value='F2 temporal',label='Umbral',info='F2 prioriza recall y usa solo bloques de entrenamiento.')
                            manual=gr.Slider(.05,.95,value=.5,step=.05,label='Umbral fijo',visible=False)
                        trainbtn=gr.Button('Entrenar y evaluar',variant='primary')
                        stale=gr.HTML('<div class="k-stale-note">Cambiaste la configuración. Vuelve a entrenar para actualizar estos resultados.</div>',visible=False)
                        summary=gr.Markdown(visible=False,elem_classes='k-result')
                        e2=gr.HTML(empty('Entrena un modelo para ver la matriz de confusión y la curva Precision-Recall.'))
                        with gr.Column(visible=False) as row2:
                            with gr.Row(equal_height=True): absplot=gr.Plot(show_label=False,label='Matriz absoluta');normplot=gr.Plot(show_label=False,label='Matriz normalizada por clase real')
                            with gr.Row(equal_height=True): pr=gr.Plot(show_label=False,label='Precision-Recall');roc=gr.Plot(show_label=False,label='ROC')
                            with gr.Row(equal_height=True): cmpbase=gr.Plot(show_label=False,label='Modelo frente a línea base');cov=gr.Plot(show_label=False,label='Cobertura')
                        rmperf=gr.HTML(visible=False)
                        metrics=gr.Dataframe(headers=['Modelo','Exactitud','F1 macro','Precisión alerta','Recall alerta','F1 alerta'],interactive=False,visible=False,label='Métricas en prueba')
                        with gr.Accordion('Comparar modelos · línea base y 3 modelos (como Auto Model)',open=False):
                            gr.Markdown('Entrena con tus datos y variables la línea base sin IA (mayoría), regresión logística, árbol y Random Forest, con la misma partición, semilla y umbral F2, y los ordena por F1 macro.',elem_classes='k-help')
                            cmpbtn=gr.Button('Comparar línea base y 3 modelos')
                            cmpfig=gr.Plot(show_label=False,label='Comparación',visible=False)
                            cmptab=gr.Dataframe(headers=['Modelo','Exactitud','Exactitud balanceada','F1 macro','Precisión alerta','Recall alerta','Average precision','Umbral'],interactive=False,visible=False,label='Métricas en prueba')
                        help_box('**Matriz de confusión:** filas = clase real; columnas = clase predicha. Las alertas omitidas son falsos negativos; las falsas alarmas, falsos positivos. La normalizada muestra porcentajes dentro de cada clase real.\n\n**Precision-Recall:** intercambio entre alertas detectadas y confiabilidad de las alertas emitidas; la línea gris es la prevalencia. **ROC** compara tasas de verdaderos y falsos positivos. Ninguna curva garantiza un buen resultado operativo.\n\n**Cobertura:** proporción de casos de prueba cuyo conjunto conforme contiene la clase real, frente al objetivo.')
                        with gr.Accordion('Árbol y registro reproducible',open=False):
                            tree=gr.Plot(show_label=False,label='Árbol de decisión',visible=False)
                            with gr.Accordion('Registro reproducible',open=False): report=gr.JSON();save=gr.Button('Guardar ejecución');saved=gr.File(label='Registro guardado')
                        with gr.Row(elem_classes='k-next-row'): nexts.append(gr.Button('Entrena un modelo para continuar',elem_classes='k-next',interactive=False))
                    # ---------------------------------------------------- 03 Explicar
                    with gr.Tab('03 Explicar',id=2):
                        gr.Markdown('## ¿Por qué predice así el modelo?\nContribuciones SHAP sobre casos de prueba y estabilidad del ranking al reentrenar.',elem_classes='k-lead')
                        n=gr.Slider(5,65,value=28,step=1,label='Días de prueba para SHAP',info='El artículo usa 28. Árboles: TreeExplainer (rápido). Logística y TabPFN: permutación.');exbtn=gr.Button('Calcular SHAP',variant='primary')
                        ext=gr.Markdown(visible=False,elem_classes='k-result')
                        e3=gr.HTML(empty('Calcula SHAP para ver qué variables pesan más en las predicciones del modelo.'))
                        glob=gr.Plot(show_label=False,label='Importancia global',visible=False)
                        help_box('**Importancia global:** promedio de la magnitud de las contribuciones. **Beeswarm:** dirección y dispersión por caso (color = valor de la variable). **Waterfall:** suma de aportes desde el valor de referencia hasta la predicción; rojo empuja hacia Alerta y verde hacia Normal. Un aporte no implica causalidad.\n\n**Bootstrap:** reentrena con muestras con reemplazo. Spearman cercano a 1 indica rankings similares; los percentiles describen variabilidad, muy incierta con pocas repeticiones.')
                        bee=gr.Plot(show_label=False,label='Beeswarm · distribución de aportes',visible=False);water=gr.Plot(show_label=False,label='Waterfall · primer caso de la muestra',visible=False)
                        with gr.Accordion('Estabilidad bootstrap (como en el artículo)',open=False):
                            with gr.Row(): bn=gr.Slider(2,15,value=5,step=1,label='Remuestreos bootstrap',scale=3);bb=gr.Button('Ejecutar bootstrap',scale=1)
                            bt=gr.Markdown(elem_classes='k-help');bg=gr.Plot(show_label=False,label='SHAP: mediana y percentiles bootstrap',visible=False);btable=gr.Dataframe(headers=['Variable','Mediana','P2.5','P97.5'],interactive=False,visible=False)
                        with gr.Row(elem_classes='k-next-row'): nexts.append(gr.Button('Entrena un modelo para continuar',elem_classes='k-next',interactive=False))
                    # ---------------------------------------------------- 04 Predecir
                    with gr.Tab('04 Predecir',id=3):
                        gr.Markdown('## Analizar nuevos casos\nUsa el modelo de la sesión y genera una ficha de revisión con trazabilidad.',elem_classes='k-lead')
                        pm=gr.Radio(['CSV diario','Manual'],value='CSV diario',label='Origen de los casos',info='CSV agregado por día; no cargues mediciones de diez minutos.')
                        pf=gr.File(file_types=['.csv'],type='filepath',label='CSV de características diarias · por ejemplo data/ejemplos_para_demo.csv',height=96,elem_classes='k-upload')
                        fields={}
                        with gr.Column(visible=False) as form:
                            sample=gr.Button('Cargar primer caso de prueba',size='sm')
                            for title,group in [('Contaminantes',FEATURES[0:4]),('Meteorología',FEATURES[4:10]),('Viento',FEATURES[10:13])]:
                                with gr.Group():
                                    gr.Markdown(f'### {title}',elem_classes='k-group-title')
                                    for start in range(0,len(group),3):
                                        with gr.Row():
                                            for f in group[start:start+3]:
                                                fields[f]=gr.Number(label=LABELS[f],info='Entre −1 y 1' if f.startswith('direccion_viento_') else f'Columna CSV: {f}')
                        fields=[fields[f] for f in FEATURES]
                        pb=gr.Button('Predecir',variant='primary')
                        ps=gr.Markdown(visible=False,elem_classes='k-result')
                        e4=gr.HTML(empty('Genera predicciones para revisar cada caso.'))
                        pg=gr.Plot(show_label=False,label='Probabilidad por caso',visible=False)
                        pt=gr.Dataframe(headers=PRED_HEADERS,interactive=False,visible=False,label='Casos y motivos de revisión',wrap=True,column_widths=['13%','10%','10%','8%','10%','10%','39%'])
                        with gr.Accordion('Diagnóstico detallado · SHAP local del caso',open=False):
                            with gr.Row(): sel=gr.Dropdown([],label='Caso para explicación local',scale=3);sb=gr.Button('Explicar caso con SHAP',scale=1)
                            sg=gr.Plot(show_label=False,label='SHAP local',visible=False)
                        with gr.Row():
                            jf=gr.File(label='Ficha JSON',visible=False)
                            with gr.Column():
                                pdfb=gr.Button('Generar ficha PDF');pdf=gr.File(label='Ficha PDF',visible=False)
                        with gr.Row(elem_classes='k-next-row'): nexts.append(gr.Button('Entrena un modelo para continuar',elem_classes='k-next',interactive=False))
                    # ---------------------------------------------------- 05 Auditar
                    with gr.Tab('05 Auditar',id=4):
                        gr.Markdown('## Confiabilidad y contexto ambiental\nContrasta el modelo con reglas sencillas, analiza su sensibilidad y consulta el significado de las variables.',elem_classes='k-lead')
                        with gr.Accordion('Sensibilidad por variable',open=True):
                            gr.Markdown('Parte del primer caso de prueba y modifica una sola variable. No es una intervención causal.',elem_classes='k-help')
                            with gr.Row(): sf=gr.Dropdown([(LABELS[f],f) for f in FEATURES if not f.startswith('direccion_viento_')],value=FEATURES[0],label='Variable',info='Seno y coseno del viento cambian juntos: no se ofrecen aquí.');sv=gr.Number(label='Nuevo valor')
                            sc=gr.Button('Comparar escenarios');scg=gr.Plot(show_label=False,label='Sensibilidad',visible=False);sct=gr.Dataframe(headers=['Caso','Valor','P alerta','Clase','Conjunto','Revisión'],interactive=False,visible=False)
                        with gr.Accordion('Líneas base e intervalo',open=False):
                            ab=gr.Button('Calcular líneas base e intervalo');at=gr.Dataframe(headers=['Método','Exactitud','F1 macro','Recall alerta'],interactive=False,visible=False);am=gr.Markdown(elem_classes='k-help')
                            gr.Markdown('### Control espurio\nDisponible con Random Forest: añade un proxy sintético de la etiqueta para comprobar que el procedimiento lo detecta.',elem_classes='k-help')
                            spb=gr.Button('Ejecutar control espurio',interactive=False);spm=gr.Markdown(elem_classes='k-help');spg=gr.Plot(show_label=False,label='Control sintético',visible=False)
                        with gr.Accordion('Diccionario de variables',open=False):
                            gr.Markdown('Datos de Cuenca, Ecuador (2018), entregados por el docente. El archivo no declara unidades: se indica la unidad probable según la magnitud de los valores; PM2.5 se trata en µg/m³.',elem_classes='k-help')
                            gr.Dataframe(value=[[LABELS[f],f,t,UNITS[f]] for f,t in zip(FEATURES,DESCRIPTIONS)],headers=['Nombre','Columna CSV','Interpretación general (no causal)','Unidad probable'],interactive=False,wrap=True)
        gr.Markdown('Universidad del Azuay · Anaela Romero · Karol Rendón · Resultados de esta sesión: exploratorios. Los resultados del artículo (V1/V2) están en results/ y results_v2/.',elem_id='k-footer')

        # ---------------------------------------------------------- estado ----
        def steps(dd,ss):
            texts=['Sin datos' if dd is None else f'{len(dd)} días cargados',
                   'Carga datos primero' if dd is None else ('Listo' if ss is None else 'Modelo entrenado'),
                   *(['Entrena un modelo primero' if ss is None else 'Listo']*3)]
            avail=[True,dd is not None,*([ss is not None]*3)]
            nxt={nb:gr.update(interactive=avail[i+1],value=f'Siguiente · {STEPS[i+1]} →' if avail[i+1] else ('Carga datos para continuar' if i==0 else 'Entrena un modelo para continuar')) for i,nb in enumerate(nexts)}
            return {**{b:gr.update(interactive=a) for b,a in zip(nav,avail)},**{m:t for m,t in zip(nav_state,texts)},**nxt}
        def hide(*cs): return {z:gr.update(value=None,visible=False) for z in cs}
        def reset_train(): return {**hide(summary,metrics,rmperf,cmpfig,cmptab),stale:gr.update(visible=False),e2:gr.update(visible=True),row2:gr.update(visible=False),**{z:None for z in (normplot,pr,absplot,roc,cov,cmpbase,report,saved)},tree:gr.update(value=None,visible=False),spb:gr.update(interactive=False)}
        def reset_explain(): return {**hide(ext,glob,bg,btable,bee,water),e3:gr.update(visible=True),bt:None}
        def reset_pred(): return {**hide(ps,pg,pt,jf,pdf,sg),e4:gr.update(visible=True),sel:gr.update(choices=[],value=None)}
        def reset_audit(): return {**hide(scg,sct,at,spg),**{z:None for z in (am,spm)}}
        OUT=[d,s,bundle,kpis,*nav,*nav_state,*nexts,rmperf,cmpfig,cmptab,vplot,story,status,e1,res1,timeline,balance,missplot,grid,feature,corr,table,hist,box,fstory,prof,cmpbase,stale,summary,e2,row2,normplot,pr,metrics,absplot,roc,cov,tree,report,saved,spb,ext,e3,glob,bee,water,bt,bg,btable,ps,e4,pg,pt,sel,sg,jf,pdf,scg,sct,at,am,spm,spg,sv]

        def navigate(i): return [gr.Tabs(selected=i),*[gr.update(elem_classes=['is-active'] if j==i else []) for j in range(len(STEPS))]]
        # Al cambiar de paso: subir al inicio del área de trabajo y forzar un resize
        # (Plotly 5 no recalcula el ancho de una gráfica que estaba en una pestaña oculta).
        GO_TOP="""()=>{const w=document.querySelector('#workspace');if(w){const y=w.getBoundingClientRect().top+window.scrollY-12;
          if(window.scrollY>y)window.scrollTo({top:y,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}
          setTimeout(()=>window.dispatchEvent(new Event('resize')),60)}"""
        for i,button in enumerate(nav):
            button.click(lambda i=i:navigate(i),None,[tabs,*nav],queue=False,show_progress='hidden').then(None,None,None,js=GO_TOP)
        for i,button in enumerate(nexts):
            button.click(lambda i=i:navigate(i+1),None,[tabs,*nav],queue=False,show_progress='hidden').then(None,None,None,js=GO_TOP)

        def onload(path,progress=gr.Progress()):
            progress(None,desc='Leyendo y agregando el dataset')
            dd,st,tb,_tl,_co,_missing,_balance=load(path)
            n_=len(dd); a_=int(.6*n_); b_=int(.8*n_)
            progress(.6,desc='Calculando estadísticas y gráficas')
            h_,bx_,fs_=feature_view(dd,FEATURES[0])
            return {d:dd,s:None,bundle:None,kpis:cards(dd),**steps(dd,None),story:gr.update(value=data_story(dd),visible=True),status:f'{st} · Archivo: `{Path(path).name}`',
                    e1:gr.update(visible=False),res1:gr.update(visible=True),timeline:KF.timeline(dd,a_,b_),balance:KF.class_balance(dd),missplot:KF.missing(dd),
                    corr:KF.correlation(dd),table:tb,grid:KF.stats_grid(dd),prof:onprofile(dd),feature:gr.update(value=FEATURES[0]),hist:h_,box:bx_,fstory:fs_,
                    vplot:visualize(dd,'Dispersión','co_media','pm25_media','Clase'),
                    **reset_train(),**reset_explain(),**reset_pred(),**reset_audit()}
        chain(loadbtn,'Cargando…','Cargar y analizar',onload,file,OUT,[story,e1])

        def ontrain(dd,*args,progress=gr.Progress()):
            st,_msg,rows,ab_,nm,prf,rc,cmpf,cv,tr,rep=train(dd,*args,progress=progress)
            return {s:st,bundle:None,kpis:cards(dd,st),**steps(dd,st),stale:gr.update(visible=False),
                    summary:gr.update(value=model_story(rep),visible=True,elem_classes=['k-result']),e2:gr.update(visible=False),row2:gr.update(visible=True),
                    normplot:nm,pr:prf,metrics:gr.update(value=rows,visible=True),rmperf:gr.update(value=EX.perf_vector_html(rep['metrics'],rep['model']),visible=True),absplot:ab_,roc:rc,cmpbase:cmpf,cov:cv,tree:gr.update(value=tr,visible=tr is not None),report:rep,saved:None,
                    spb:gr.update(interactive=rep['model'] in FOREST),sv:suggest(st,sf_default),**reset_explain(),**reset_pred(),**reset_audit()}
        chain(trainbtn,'Entrenando…','Entrenar y evaluar',ontrain,[d,fs,model,trees,depth,c,seed,level,mode,manual],OUT,[summary,e2])

        def mark_stale(ss):
            if ss is None: return [gr.update()]*4  # aún no hay resultados que marcar
            return {stale:gr.update(visible=True),summary:gr.update(elem_classes=['k-result','is-stale']),ext:gr.update(elem_classes=['k-result','is-stale']),ps:gr.update(elem_classes=['k-result','is-stale'])}
        for comp in (fs,model,trees,depth,c,seed,level,mode,manual):
            comp.input(mark_stale,s,[stale,summary,ext,ps],queue=False,show_progress='hidden')
        model.change(lambda m:(gr.update(visible=m==NAMES[2]),gr.update(visible=m in NAMES[1:3]),gr.update(visible=m==NAMES[0])),model,[trees,depth,c],queue=False,show_progress='hidden')
        mode.change(lambda m:gr.update(visible=m=='Fijo'),mode,manual,queue=False,show_progress='hidden')

        def feature_view(dd,f):
            if dd is None: raise gr.Error('Cargue datos primero.')
            h,b=KF.feature_detail(dd,f);v=dd[f].dropna();msg=f'**{LABELS[f]}:** {DESCRIPTIONS[FEATURES.index(f)]}. {len(v)} valores disponibles de {len(dd)}; '+(f'mediana {v.median():.3f}, Q1 {v.quantile(.25):.3f}, Q3 {v.quantile(.75):.3f}.' if len(v) else 'sin datos válidos.')+f' Unidad probable: {UNITS[f]} (el archivo no la declara).';return h,b,msg
        feature.change(feature_view,[d,feature],[hist,box,fstory],show_progress_on=[hist])
        def onprofile(dd):
            if dd is None: raise gr.Error('Cargue datos primero.')
            return [[LABELS[row[0]],*row[1:],round(float(dd[row[0]].iloc[:int(.6*len(dd))].mean()),3)] for row in profile(dd)]
        save.click(save_run,s,saved).success(lambda:gr.Info('Ejecución guardada en experiments/.'))

        def onexplain(ss,k,progress=gr.Progress()):
            msg,g,be,w=explain_session(ss,k,progress=progress)
            return {ext:gr.update(value=msg,visible=True,elem_classes=['k-result']),e3:gr.update(visible=False),glob:gr.update(value=g,visible=True),bee:gr.update(value=be,visible=True),water:gr.update(value=w,visible=True)}
        chain(exbtn,'Calculando SHAP…','Calcular SHAP',onexplain,[s,n],OUT,[ext,e3])
        def onboot(ss,k,progress=gr.Progress()):
            progress(None,desc=f'Reentrenando {int(k)} muestras bootstrap…')
            msg,fig,rows=_figs(*bootstrap(ss,k))
            # kori_pro_tools no se modifica: nombres legibles y 4 decimales se aplican aquí.
            for tr in fig.data:
                if tr.y is not None: tr.y=[label(v) for v in tr.y]
            rows=[[label(r[0]),*[round(float(v),4) for v in r[1:]]] for r in rows]
            return msg,gr.update(value=fig,visible=True),gr.update(value=rows,visible=True)
        chain(bb,'Ejecutando bootstrap…','Ejecutar bootstrap',onboot,[s,bn],[bt,bg,btable],[bt])

        pm.change(lambda m:(gr.update(visible=m=='CSV diario'),gr.update(visible=m=='Manual')),pm,[pf,form],queue=False,show_progress='hidden');sample.click(example,s,fields)
        def onpred(ss,*args,progress=gr.Progress()):
            progress(None,desc='Calculando probabilidades y conjuntos conformes')
            bu,tb,fig,js,msg,choices=predict(ss,*args)
            return {bundle:bu,ps:gr.update(value=msg,visible=True,elem_classes=['k-result']),e4:gr.update(visible=False),pg:gr.update(value=fig,visible=True),pt:gr.update(value=tb,visible=True),jf:gr.update(value=js,visible=True),sel:choices,sg:None,pdf:gr.update(value=None,visible=False)}
        chain(pb,'Prediciendo…','Predecir',onpred,[s,pm,pf,*fields],OUT,[ps,e4])
        def onlocal(ss,bu,choice,progress=gr.Progress()):
            progress(None,desc='Calculando SHAP local del caso')
            bu,fig,js=shap_guard(local_shap,ss,bu,choice); return bu,gr.update(value=fig,visible=True),js,gr.update(value=None,visible=False)
        chain(sb,'Calculando SHAP…','Explicar caso con SHAP',onlocal,[s,bundle,sel],[bundle,sg,jf,pdf],[sg])
        def onpdf(bu,progress=gr.Progress()):
            progress(None,desc='Generando ficha PDF'); path=export_pdf(bu); gr.Info('Ficha PDF generada: Ficha_KORI.pdf'); return gr.update(value=path,visible=True)
        chain(pdfb,'Generando PDF…','Generar ficha PDF',onpdf,bundle,pdf,[pdfb])

        # ------------------------------------------------ 01 Visualizaciones ----
        def visualize(dd,kind,x,y,color):
            if dd is None: raise gr.Error('Cargue datos primero.')
            name=lambda c:'PM2.5 diaria' if c=='pm25_media' else label(c)
            cls=dd.alerta.map({0:'Normal',1:'Alerta'}); fig=go.Figure()
            groups=[('Normal','bajo'),('Alerta','alto')] if color=='Clase' else [(None,None)]
            if kind=='Serie temporal':
                fig.add_trace(go.Scatter(x=dd.fecha,y=dd[x],mode='lines',name=name(x),line=dict(color=T['accent'],width=1.3)))
                if color=='Clase':
                    hi=dd[dd.alerta==1]; fig.add_trace(go.Scatter(x=hi.fecha,y=hi[x],mode='markers',name='Días con Alerta',marker=dict(color=RISK['alto'][0],size=6,symbol='diamond')))
                fig.update_layout(title=f'{name(x)} en el tiempo',yaxis_title=name(x))
            else:
                for g,lvl in groups:
                    sub=dd if g is None else dd[cls==g]; col=T['accent'] if g is None else RISK[lvl][0]; lab=g or 'Días'
                    if kind=='Dispersión': fig.add_trace(go.Scatter(x=sub[x],y=sub[y],mode='markers',name=lab,marker=dict(color=col,size=7,opacity=.8)))
                    elif kind=='Histograma': fig.add_trace(go.Histogram(x=sub[x],name=lab,marker_color=col,opacity=.75,nbinsx=24))
                    else: fig.add_trace(go.Box(y=sub[x],name=lab,marker_color=col,boxpoints='outliers'))
                if kind=='Dispersión': fig.update_layout(title=f'{name(y)} frente a {name(x)}',xaxis_title=name(x),yaxis_title=name(y))
                elif kind=='Histograma': fig.update_layout(title=f'Distribución de {name(x)}',barmode='overlay',xaxis_title=name(x),yaxis_title='Días')
                else: fig.update_layout(title=f'{name(x)} por clase',yaxis_title=name(x))
            return style_plotly(fig,height=440)
        for comp in (vkind,vx,vy,vcolor): comp.change(visualize,[d,vkind,vx,vy,vcolor],vplot,show_progress_on=[vplot])

        # ------------------------------------------------ 02 Comparar modelos ----
        def compare_session(dd,fsv,seedv,levelv,progress=gr.Progress()):
            if dd is None: raise gr.Error('Cargue datos primero.')
            res={}
            for i,name in enumerate(NAMES[:3]):
                progress(i/3,desc=f'Entrenando {name} ({i+1}/3)')
                st=fit(dd,fsv,name,180,4,.1,seedv,levelv,'F2 temporal',.5)[0]; res[name]=st['report']['metrics']; base=st['report']['baseline']
            rows,fig=EX.comparison({'metrics':{'mayoria':base,**res}})
            rows=sorted(rows,key=lambda r:-r[3])
            return gr.update(value=fig,visible=True),gr.update(value=rows,visible=True)
        chain(cmpbtn,'Comparando…','Comparar línea base y 3 modelos',compare_session,[d,fs,seed,level],[cmpfig,cmptab],[cmpbtn])

        sf_default=FEATURES[0]
        def suggest(ss,f):
            if ss is None: return gr.update()
            col=ss['x'][:ss['a'],ss['features'].index(f)] if f in ss['features'] else None
            return gr.update(value=None if col is None else round(float(np.nanpercentile(col,75)),3),info='Sugerido: percentil 75 del entrenamiento (cámbialo libremente).')
        sf.change(suggest,[s,sf],sv,queue=False,show_progress='hidden')
        sc.click(_scenario_view,[s,sf,sv],[scg,sct],show_progress_on=[scg])
        chain(ab,'Calculando…','Calcular líneas base e intervalo',audit_experiment,s,[at,am],[at])
        # El control espurio solo se habilita con Random Forest: al terminar se restaura según el modelo.
        sp=spb.click(lock('Ejecutando control…'),None,spb,queue=False,show_progress='hidden').then(spurious,s,[spm,spg],show_progress_on=[spg])
        restore=lambda ss:gr.update(value='Ejecutar control espurio',interactive=ss is not None and ss['report']['model'] in FOREST)
        sp.success(restore,s,spb,queue=False,show_progress='hidden'); sp.failure(restore,s,spb,queue=False,show_progress='hidden')
    return app

if __name__=='__main__': build().queue(default_concurrency_limit=1).launch(server_name='127.0.0.1',server_port=7860,inbrowser=True,theme=gradio_theme(),css=CSS,max_file_size='30mb',footer_links=[],show_error=True)
