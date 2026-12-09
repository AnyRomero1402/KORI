"""Gráficas Plotly de KORI-XER Studio con un mismo estilo (tema 'kori').

Reemplaza las figuras de Matplotlib de la interfaz para que todas tengan el mismo tamaño,
tipografía, colores y herramientas interactivas (zoom, descarga PNG), como en RapidMiner.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve, auc

from kori_theme import T, RISK, SERIES, PLOTLY_SEQ, PLOTLY_DIV, MONO, label, style_plotly, threshold_line
from prepare_data import FEATURES

CLASSES = ['Normal', 'Alerta']
CLASS_COLOR = {'Normal': RISK['bajo'][0], 'Alerta': RISK['alto'][0]}
UNIT_PM = 'µg/m³'


def _finish(fig, title, height=360, **layout):
    # Título pegado a la izquierda del contenedor: no choca con la barra de herramientas (derecha).
    fig.update_layout(title=dict(text=title, x=.012, xref='container', xanchor='left', y=.975, yref='container', yanchor='top'), **layout)
    return style_plotly(fig, height)


# ------------------------------------------------------------------ 01 Datos ----
def timeline(d, a, b, threshold=15):
    """Serie diaria de PM2.5 con huecos reales (días descartados) y bandas de partición."""
    full = d.set_index('fecha').asfreq('D')  # los días sin datos válidos quedan como hueco
    fig = go.Figure(go.Scatter(x=full.index, y=full.pm25_media, mode='lines', name='PM2.5 diaria',
                               line=dict(color=T['accent'], width=1.4), connectgaps=False,
                               hovertemplate='%{x|%d/%m/%Y}<br>PM2.5 %{y:.1f} ' + UNIT_PM + '<extra></extra>'))
    hi = d[d.pm25_media > threshold]
    fig.add_trace(go.Scatter(x=hi.fecha, y=hi.pm25_media, mode='markers', name='Día con Alerta (> 15)',
                             marker=dict(color=RISK['alto'][0], size=6, symbol='diamond'),
                             hovertemplate='%{x|%d/%m/%Y}<br>PM2.5 %{y:.1f}<extra>Alerta</extra>'))
    for (x0, x1, txt, col) in [(d.fecha.iloc[0], d.fecha.iloc[a - 1], 'Entrenamiento', T['surface']),
                               (d.fecha.iloc[a], d.fecha.iloc[b - 1], 'Calibración', T['accent_tint']),
                               (d.fecha.iloc[b], d.fecha.iloc[-1], 'Prueba', RISK['incierto'][2])]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, opacity=.9 if col != T['surface'] else 0, line_width=0, layer='below')
        mid = x0 + (x1 - x0) / 2
        fig.add_annotation(x=mid, y=1, yref='paper', yanchor='bottom', text=txt, showarrow=False,
                           font=dict(size=11, color=T['text_muted']))
    threshold_line(fig, threshold, 'Umbral 15')
    fig.update_yaxes(title=f'PM2.5 ({UNIT_PM})', rangemode='tozero')
    fig.update_layout(legend=dict(orientation='h', y=-.16, x=0, xanchor='left', yanchor='top'))
    return _finish(fig, 'Serie diaria de PM2.5 y partición cronológica', 420, margin=dict(t=64, b=80))


def class_balance(d):
    n = d.alerta.value_counts().reindex([0, 1], fill_value=0)
    fig = go.Figure(go.Bar(x=[int(n[0]), int(n[1])], y=CLASSES, orientation='h',
                           marker_color=[CLASS_COLOR['Normal'], CLASS_COLOR['Alerta']],
                           text=[f'{int(n[0])} días · {n[0]/n.sum():.1%}', f'{int(n[1])} días · {n[1]/n.sum():.1%}'],
                           textposition='auto', hovertemplate='%{y}: %{x} días<extra></extra>'))
    fig.update_xaxes(title='Días')
    return _finish(fig, 'Balance de clases (etiqueta)', 420, showlegend=False, margin=dict(t=64))


def missing(d):
    z = d[FEATURES].isna().mean().sort_values() * 100
    fig = go.Figure(go.Bar(x=z.values, y=[label(c) for c in z.index], orientation='h', marker_color=T['accent'],
                           text=[f'{v:.1f} %' for v in z.values], textposition='outside',
                           hovertemplate='%{y}: %{x:.1f} % faltantes<extra></extra>'))
    fig.update_xaxes(title='% de días con dato faltante', range=[0, max(5, z.max() * 1.25)])
    return _finish(fig, 'Valores faltantes por variable', 420, showlegend=False, margin=dict(l=170, t=64))


def correlation(d):
    z = d[FEATURES + ['pm25_media']].corr(method='spearman')
    names = [label(c) if c != 'pm25_media' else 'PM2.5 (objetivo)' for c in z.columns]
    fig = go.Figure(go.Heatmap(z=z.values, x=names, y=names, zmin=-1, zmax=1, colorscale=PLOTLY_DIV,
                               text=np.round(z.values, 2), texttemplate='%{text}', textfont=dict(size=9, family=MONO),
                               colorbar=dict(title='ρ', thickness=12),
                               hovertemplate='%{y} × %{x}<br>ρ = %{z:.2f}<extra></extra>'))
    fig.update_xaxes(tickangle=-40, tickfont=dict(size=10))
    fig.update_yaxes(autorange='reversed', tickfont=dict(size=10))
    return _finish(fig, 'Correlación de Spearman (incluye PM2.5 objetivo)', 600, margin=dict(l=170, b=150))


def stats_grid(d):
    """Estadísticas tipo RapidMiner: un histograma por variable, coloreado por clase."""
    cols = 3
    rows = int(np.ceil(len(FEATURES) / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[label(f) for f in FEATURES],
                        vertical_spacing=.075, horizontal_spacing=.06)
    cls = d.alerta.map({0: 'Normal', 1: 'Alerta'})
    for i, f in enumerate(FEATURES):
        r, c = i // cols + 1, i % cols + 1
        for k in CLASSES:
            v = d.loc[cls == k, f].dropna()
            fig.add_trace(go.Histogram(x=v, name=k, legendgroup=k, showlegend=i == 0, nbinsx=20,
                                       histnorm='probability density', marker_color=CLASS_COLOR[k], opacity=.7,
                                       hovertemplate=f'{label(f)}<br>%{{x}}<extra>{k}</extra>'), row=r, col=c)
    fig.update_layout(barmode='overlay', bargap=.05)
    fig.update_annotations(font=dict(size=11, color=T['text']))
    fig.update_xaxes(tickfont=dict(size=9)); fig.update_yaxes(showticklabels=False)
    return _finish(fig, 'Distribución de cada variable por clase (densidad)', 190 * rows + 90,
                   margin=dict(t=96, l=24, r=24, b=32))


def feature_detail(d, f):
    """Histograma y caja de una variable, separados por clase."""
    cls = d.alerta.map({0: 'Normal', 1: 'Alerta'})
    h = go.Figure(); b = go.Figure()
    for k in CLASSES:
        v = d.loc[cls == k, f].dropna()
        h.add_trace(go.Histogram(x=v, name=k, marker_color=CLASS_COLOR[k], opacity=.75, nbinsx=24))
        b.add_trace(go.Box(y=v, name=k, marker_color=CLASS_COLOR[k], boxpoints='outliers', boxmean=True))
    h.update_layout(barmode='overlay'); h.update_xaxes(title=label(f)); h.update_yaxes(title='Días')
    b.update_yaxes(title=label(f))
    return _finish(h, f'Histograma · {label(f)}', 340), _finish(b, f'Caja por clase · {label(f)}', 340, showlegend=False)


# --------------------------------------------------------------- 02 Entrenar ----
def confusion(cm, normalized=False):
    cm = np.asarray(cm, float)
    vals = cm / cm.sum(1, keepdims=True) if normalized else cm
    names = [['Verdaderos negativos', 'Falsos positivos'], ['Falsos negativos', 'Verdaderos positivos']]
    fig = go.Figure(go.Heatmap(z=vals, x=['Normal', 'Alerta'], y=['Normal', 'Alerta'], colorscale=PLOTLY_SEQ,
                               zmin=0, zmax=1 if normalized else vals.max(), showscale=False,
                               customdata=names, xgap=3, ygap=3,
                               hovertemplate='Real %{y} · Predicha %{x}<br>%{customdata}<extra></extra>'))
    top = 1 if normalized else vals.max()
    for i in range(2):
        for j in range(2):
            dark = vals[i, j] > .6 * top  # texto oscuro sobre celdas claras: contraste legible
            main = f'{vals[i, j]:.1%}' if normalized else f'{int(cm[i, j])}'
            sub = f'<br><span style="font-size:11px">n = {int(cm[i, j])} · {names[i][j].lower()}</span>' if normalized \
                else f'<br><span style="font-size:11px">{names[i][j].lower()}</span>'
            fig.add_annotation(x=['Normal', 'Alerta'][j], y=['Normal', 'Alerta'][i], text=main + sub, showarrow=False,
                               font=dict(size=20, family=MONO, color=T['on_accent'] if dark else T['text']))
    fig.update_xaxes(title='Clase predicha', side='bottom', tickfont=dict(size=13))
    fig.update_yaxes(title='Clase real', autorange='reversed', tickfont=dict(size=13))
    t = 'Matriz de confusión · % por clase real' if normalized else 'Matriz de confusión · conteos'
    return _finish(fig, t, 360, margin=dict(l=80, r=24, t=56, b=60))


def pr_curve(y, p):
    pr, rc, _ = precision_recall_curve(y, p)
    fig = go.Figure(go.Scatter(x=rc, y=pr, mode='lines', name='Modelo', line=dict(color=SERIES[0], width=2, shape='hv')))
    fig.add_hline(y=float(np.mean(y)), line_dash='dash', line_color=SERIES[1],
                  annotation_text=f'Prevalencia {np.mean(y):.0%}', annotation_font=dict(color=T['text_muted']))
    fig.update_xaxes(title='Recall (alertas detectadas)', range=[0, 1.02])
    fig.update_yaxes(title='Precisión', range=[0, 1.05])
    return _finish(fig, 'Curva Precision-Recall', 340)


def roc(y, p):
    f, r, _ = roc_curve(y, p)
    fig = go.Figure(go.Scatter(x=f, y=r, mode='lines', name=f'Modelo · AUC {auc(f, r):.3f}',
                               line=dict(color=SERIES[0], width=2, shape='hv')))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Azar', line=dict(color=SERIES[1], dash='dash')))
    fig.update_xaxes(title='Tasa de falsos positivos', range=[0, 1]); fig.update_yaxes(title='Tasa de verdaderos positivos', range=[0, 1.02])
    return _finish(fig, 'Curva ROC', 340)


def model_vs_baseline(m, base, name):
    keys = [('accuracy', 'Exactitud'), ('f1_macro', 'F1 macro'), ('recall_alerta', 'Recall alerta'), ('precision_alerta', 'Precisión alerta')]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[k[1] for k in keys], y=[base[k[0]] for k in keys], name='Mayoría (sin IA)', marker_color=SERIES[1],
                         text=[f'{base[k[0]]:.2f}' for k in keys], textposition='outside'))
    fig.add_trace(go.Bar(x=[k[1] for k in keys], y=[m[k[0]] for k in keys], name=name, marker_color=SERIES[0],
                         text=[f'{m[k[0]]:.2f}' for k in keys], textposition='outside'))
    fig.update_yaxes(range=[0, 1.12], title='Valor en prueba')
    return _finish(fig, 'Modelo frente a la línea base', 340, barmode='group')


def coverage(report, level):
    keys = [('coverage', 'Global'), ('coverage_normal', 'Normal'), ('coverage_alerta', 'Alerta'), ('ambiguous_rate', 'Conjuntos ambiguos')]
    fig = go.Figure()
    for src, name, col in [('global', 'Conformal global', SERIES[0]), ('mondrian', 'Mondrian (por clase)', SERIES[2])]:
        v = [report[src][k] for k, _ in keys]
        fig.add_trace(go.Bar(x=[n for _, n in keys], y=v, name=name, marker_color=col,
                             text=[f'{x:.0%}' for x in v], textposition='outside'))
    fig.add_hline(y=level / 100, line_dash='dash', line_color=T['text_subtle'],
                  annotation_text=f'Objetivo {level:.0f} %', annotation_position='bottom right',
                  annotation_font=dict(color=T['text_muted']))
    fig.update_yaxes(range=[0, 1.15], tickformat='.0%', title='Proporción de días de prueba')
    return _finish(fig, 'Cobertura conforme observada en prueba', 340, barmode='group')


# ---------------------------------------------------------------- 03 Explicar ----
def shap_importance(names, mean_abs):
    order = np.argsort(mean_abs)
    fig = go.Figure(go.Bar(x=np.asarray(mean_abs)[order], y=np.asarray(names)[order], orientation='h',
                           marker_color=T['accent'], text=[f'{v:.3f}' for v in np.asarray(mean_abs)[order]],
                           textposition='outside', hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
    fig.update_xaxes(title='Media |SHAP| · aporte a P(Alerta)', range=[0, max(mean_abs) * 1.2])
    return _finish(fig, 'Importancia global SHAP', 460, showlegend=False, margin=dict(l=170))


def shap_beeswarm(names, values, data):
    """Beeswarm: un punto por caso; color = valor de la variable normalizado (bajo → alto)."""
    values = np.asarray(values); data = np.asarray(data, float)
    order = np.argsort(np.abs(values).mean(0))
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for rank, j in enumerate(order):
        col = data[:, j]
        lo, hi = np.nanmin(col), np.nanmax(col)
        norm = (col - lo) / (hi - lo) if hi > lo else np.full(len(col), .5)
        fig.add_trace(go.Scatter(x=values[:, j], y=rank + rng.uniform(-.18, .18, len(col)), mode='markers',
                                 marker=dict(color=norm, colorscale=[[0, '#E0A96D'], [.5, '#7C8DA6'], [1, '#22D3EE']],
                                             cmin=0, cmax=1, size=8, opacity=.85,
                                             colorbar=dict(title='Valor', tickvals=[0, 1], ticktext=['Bajo', 'Alto'],
                                                           thickness=10, len=.6) if rank == len(order) - 1 else None,
                                             showscale=rank == len(order) - 1),
                                 showlegend=False, customdata=col,
                                 hovertemplate=f'{names[j]}<br>SHAP %{{x:.4f}}<br>valor %{{customdata:.3f}}<extra></extra>'))
    fig.add_vline(x=0, line_color=T['border_strong'], line_width=1)
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=[names[j] for j in order])
    fig.update_xaxes(title='Aporte SHAP a P(Alerta) · derecha empuja hacia Alerta')
    return _finish(fig, 'Beeswarm · distribución de aportes por caso', 500, margin=dict(l=170))


def shap_waterfall(names, values, base, inputs, title):
    values = np.asarray(values)
    order = np.argsort(np.abs(values))[::-1][:10]
    rest = values.sum() - values[order].sum()
    labels = [f'{names[j]} = {inputs[j]:.3g}' if np.isfinite(inputs[j]) else f'{names[j]} = faltante' for j in order]
    vals = list(values[order])
    if abs(rest) > 0 and len(values) > len(order):
        labels.append(f'Otras {len(values) - len(order)} variables'); vals.append(rest)
    cum = base + np.cumsum([0] + vals)
    lo, hi = float(min(cum.min(), base)), float(max(cum.max(), base))
    pad = (hi - lo) * .18 + 1e-6
    fig = go.Figure(go.Waterfall(orientation='h', y=labels + ['P(Alerta) del caso'], x=vals + [None],
                                 measure=['relative'] * len(vals) + ['total'], base=base,
                                 increasing=dict(marker=dict(color=RISK['alto'][0])),
                                 decreasing=dict(marker=dict(color=RISK['bajo'][0])),
                                 totals=dict(marker=dict(color=T['accent'])),
                                 text=[f'{v:+.3f}' for v in vals] + [f'{base + sum(vals):.3f}'],
                                 textposition='outside', cliponaxis=False, connector=dict(line=dict(color=T['border_strong']))))
    fig.update_yaxes(autorange='reversed')
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.add_vline(x=base, line_dash='dot', line_color=T['text_subtle'],
                  annotation_text=f'Referencia E[f(x)] = {base:.3f}', annotation_position='top',
                  annotation_font=dict(color=T['text_muted'], size=11))
    fig.update_xaxes(title='P(Alerta) · rojo empuja hacia Alerta, verde hacia Normal')
    return _finish(fig, title, 460, showlegend=False, margin=dict(l=230, t=72))


# --------------------------------------------------------------- 04 Predecir ----
def probability_bars(ids, p, levels, risk_marker, threshold):
    fig = go.Figure(go.Bar(x=[f'{i + 1} · {z}' for i, z in enumerate(ids)], y=p, marker=risk_marker(levels),
                           text=[f'{v:.0%}' for v in p], textposition='outside',
                           customdata=[RISK[l][3] for l in levels],
                           hovertemplate='%{x}<br>P(Alerta) %{y:.1%}<br>Nivel: %{customdata}<extra></extra>'))
    threshold_line(fig, threshold, f'Umbral {threshold:.0%}')
    top = max(float(np.max(p)) * 1.35, threshold * 1.8, .1)
    fig.update_yaxes(range=[0, min(1, top)], tickformat='.0%', title='P(Alerta)')
    fig.update_xaxes(tickangle=-35)
    return _finish(fig, 'Probabilidad de Alerta por caso', 380, bargap=.35, showlegend=False)
