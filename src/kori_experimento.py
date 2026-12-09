"""Tablas de rendimiento al estilo de RapidMiner para el laboratorio (paso 02).

perf_vector_html: PerformanceVector con la matriz en formato RapidMiner (class precision / class recall).
comparison: tabla y gráfica de la línea base sin IA frente a los modelos.
Usa los tokens de kori_theme (sin valores HEX propios).
"""
from html import escape
import plotly.graph_objects as go
from kori_theme import T, SERIES, style_plotly

NAMES = {'mayoria': 'Mayoría (sin IA)', 'persistencia': 'Persistencia (sin IA)', 'logistica': 'Regresión logística',
         'arbol': 'Árbol de decisión', 'bosque': 'Random Forest', 'tabpfn': 'TabPFN'}
BASELINES = ('mayoria', 'persistencia')


# -------------------------------------------------------------- rendimiento ----
def perf_vector_html(m, name):
    """PerformanceVector como en RapidMiner: matriz con filas = predicción, columnas = clase real."""
    (tn, fp), (fn, tp) = m['confusion']
    def pct(a, b): return f'{a / b:.2%}' if b else '—'
    rows = [('pred. Normal', tn, fn, pct(tn, tn + fn)), ('pred. Alerta', fp, tp, pct(tp, fp + tp))]
    cell = lambda v, k: f'<td class="k-pv-{k if (k == "ok" or v) else "ok"}">{v}</td>'   # FP/FN se resaltan solo si hay errores
    body = ''.join(f'<tr><th>{r}</th>{cell(a, "ok" if i == 0 else "fp")}{cell(b, "fn" if i == 0 else "ok")}<td class="k-pv-cp">{c}</td></tr>'
                   for i, (r, a, b, c) in enumerate(rows))
    body += (f'<tr class="k-pv-recall"><th>class recall</th><td>{pct(tn, tn + fp)}</td><td>{pct(tp, fn + tp)}</td><td></td></tr>')
    ap = f"{m['ap_alerta']:.3f}" if m.get('ap_alerta') is not None else '—'
    stats = [('accuracy', f"{m['accuracy']:.2%}"), ('balanced accuracy', f"{m['balanced_accuracy']:.2%}"),
             ('f1 macro', f"{m['f1_macro']:.3f}"), ('precision (Alerta)', f"{m['precision_alerta']:.3f}"),
             ('recall (Alerta)', f"{m['recall_alerta']:.3f}"), ('average precision', ap),
             ('brier', f"{m['brier']:.3f}"), ('umbral', f"{m['threshold']:.2f}")]
    st = ''.join(f'<div><span>{k}</span><b>{v}</b></div>' for k, v in stats)
    return (f'<div class="k-pv"><div class="k-pv-title">PerformanceVector · {escape(name)}</div>'
            f'<div class="k-pv-grid"><table><thead><tr><th>accuracy: {m["accuracy"]:.2%}</th><th>true Normal</th><th>true Alerta</th>'
            f'<th>class precision</th></tr></thead><tbody>{body}</tbody></table><div class="k-pv-stats">{st}</div></div>'
            f'<p class="k-pv-note">VN {tn} · FP {fp} (falsas alarmas: vigilancia innecesaria) · FN {fn} (alertas omitidas: '
            f'avisos que no llegan) · VP {tp}. Los dos errores tienen costos distintos.</p></div>')


def comparison(r):
    keys = list(r['metrics'])
    rows = [[NAMES.get(k, k), round(m['accuracy'], 3), round(m['balanced_accuracy'], 3), round(m['f1_macro'], 3),
             round(m['precision_alerta'], 3), round(m['recall_alerta'], 3),
             None if m.get('ap_alerta') is None else round(m['ap_alerta'], 3), round(m['threshold'], 2)]
            for k, m in ((k, r['metrics'][k]) for k in keys)]
    fig = go.Figure()
    for metric, lab, col in [('f1_macro', 'F1 macro', SERIES[0]), ('recall_alerta', 'Recall de alerta', SERIES[2]),
                             ('ap_alerta', 'Average precision', SERIES[3])]:
        fig.add_trace(go.Bar(x=[NAMES.get(k, k) for k in keys], y=[r['metrics'][k].get(metric) or 0 for k in keys], name=lab,
                             marker_color=col, hovertemplate='%{x}<br>' + lab + ': %{y:.3f}<extra></extra>'))
    for k in keys:
        if k in BASELINES:
            fig.add_vrect(x0=keys.index(k) - .5, x1=keys.index(k) + .5, fillcolor=T['surface_alt'], opacity=1, line_width=0, layer='below')
    fig.update_layout(title='Comparación de modelos en prueba (las líneas base sin IA van sombreadas)', barmode='group',
                      yaxis=dict(range=[0, 1.05], title='Valor'), bargap=.25, height=380)
    return rows, style_plotly(fig)
