"""KORI-XER Studio · sistema de diseño compartido (tema "Panel de control": oscuro con cian).

Única fuente de verdad de colores, tipografía y estilo de gráficas. La interfaz
(app_kori_desktop.py) y el módulo que genera sus figuras (kori_studio_lab.py) no
escriben valores HEX directamente: importan los tokens de aquí.

Al importar este módulo se aplican los rcParams de Matplotlib y se registra la
plantilla 'kori' de Plotly como predeterminada, de modo que también las figuras
de módulos que no se modifican (kori_pro_tools, SHAP) heredan el estilo.
La ficha PDF se imprime: usa la paleta clara PRINT / RISK_PRINT con print_style().
"""
import logging
import inspect
import gradio as gr
import plotly.graph_objects as go
import plotly.io as pio
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from prepare_data import FEATURES

# ---------------------------------------------------------------- tokens ----
# Contraste WCAG 2.1 verificado sobre surface (#101B2D): text 14.6 · muted 8.1 · subtle 5.7 ·
# border_strong ≥ 3 (controles) · accent 9.6 · texto oscuro sobre accent 10.5.
T = dict(
    bg='#0A1220', surface='#101B2D', surface_alt='#0D1727', raised='#15233A',
    text='#E6EDF7', text_muted='#A3B3C9', text_subtle='#8496B0',
    border='#1E2D45', border_strong='#5A7192', grid='#1A2840',
    accent='#22D3EE', accent_hover='#67E8F9', accent_tint='#0F2E3D', accent_text='#67E8F9',
    band_test='#13263A', on_accent='#04121A',
)
RISK = {  # relleno (≥ 3:1 sobre surface), texto (≥ 4.5:1 sobre su tinte), tinte, rótulo
    'bajo':     ('#4ADE80', '#86EFAC', '#0E2E1C', 'Bajo'),
    'medio':    ('#FBBF24', '#FCD34D', '#3A2A08', 'Revisar'),
    'alto':     ('#F87171', '#FCA5A5', '#3A1418', 'Alerta'),
    'incierto': ('#A78BFA', '#C4B5FD', '#251C44', 'Ambiguo'),
    'sin_dato': ('#7C8DA6', '#A3B3C9', '#1A2436', 'Sin dato'),
}
SERIES = ['#22D3EE', '#7C8DA6', '#818CF8', '#E0A96D']   # modelo · referencia · Mondrian · tierra
SEQ = ['#101B2D', '#123349', '#155E75', '#0E9FB8', '#67E8F9']
DIV = ['#E0A96D', '#6B4A2E', '#16243A', '#1F6F86', '#22D3EE']   # tierra ← 0 → cian (no rojo/verde)
# Valor de la variable en el beeswarm (bajo → alto): no es riesgo, por eso tierra → gris → cian.
FEAT = ['#E0A96D', '#7C8DA6', '#22D3EE']
SHAP_POS, SHAP_NEG = RISK['alto'][0], RISK['bajo'][0]
FONT = 'IBM Plex Sans, Segoe UI, Arial, sans-serif'
MONO = 'JetBrains Mono, Cascadia Mono, Consolas, monospace'
PLOTLY_SEQ = [[i / 4, c] for i, c in enumerate(SEQ)]
PLOTLY_DIV = [[i / 4, c] for i, c in enumerate(DIV)]
HATCH_MPL, HATCH_PLOTLY = '//', '/'

# Ficha PDF (se imprime): paleta clara con contraste verificado sobre blanco.
PRINT = dict(surface='#FFFFFF', text='#14262E', text_muted='#4A5E66', accent='#0E7490',
             grid='#E3E9E8', border_strong='#7D8F94')
RISK_PRINT = {
    'bajo':  ('#2F8A68', '#23694F', '#E4F2EC', 'Bajo'),
    'medio': ('#B07A0E', '#7A5600', '#FBF0D6', 'Revisar'),
    'alto':  ('#A3271F', '#A3271F', '#F9E3E0', 'Alerta'),
}
SHAP_POS_PRINT, SHAP_NEG_PRINT = RISK_PRINT['alto'][0], RISK_PRINT['bajo'][0]

LABELS = dict(zip(FEATURES, [
    'Ozono (O₃)', 'Monóxido de carbono (CO)', 'Dióxido de nitrógeno (NO₂)',
    'Dióxido de azufre (SO₂)', 'Temperatura media', 'Humedad relativa',
    'Punto de rocío', 'Presión atmosférica', 'Radiación solar',
    'Precipitación acumulada', 'Velocidad del viento',
    'Dirección del viento · seno', 'Dirección del viento · coseno']))
GROUPS = [  # ficha manual agrupada por familia
    ('Contaminantes', FEATURES[0:4]),
    ('Meteorología', FEATURES[4:10]),
    ('Viento', FEATURES[10:13]),
]


def label(f):
    return LABELS.get(f, f)


def risk_level(classification, reasons):
    if classification == 'Alerta':
        return 'alto'
    return 'medio' if reasons else 'bajo'


# ---------------------------------------------------------------- Gradio ----
def gradio_theme():
    p = dict(
        body_background_fill=T['bg'], body_text_color=T['text'],
        body_text_color_subdued=T['text_muted'],
        background_fill_primary=T['surface'], background_fill_secondary=T['surface_alt'],
        border_color_primary=T['border'], border_color_accent=T['accent'],
        block_background_fill=T['surface'], block_border_color=T['border'],
        block_border_width='1px', block_radius='10px', block_shadow='none',
        block_label_background_fill=T['surface'], block_label_text_color=T['text_muted'],
        block_label_border_color=T['border'],
        block_title_background_fill='transparent',
        block_title_text_color=T['text'], block_info_text_color=T['text_subtle'],
        panel_background_fill=T['surface_alt'], panel_border_color=T['border'],
        input_background_fill=T['surface_alt'], input_background_fill_focus=T['surface_alt'],
        input_border_color=T['border_strong'], input_border_color_hover=T['accent'],
        input_border_color_focus=T['accent'], input_placeholder_color=T['text_subtle'],
        input_radius='8px', input_shadow='none', input_shadow_focus='none',
        button_primary_background_fill=T['accent'],
        button_primary_background_fill_hover=T['accent_hover'],
        button_primary_text_color=T['on_accent'], button_primary_text_color_hover=T['on_accent'],
        button_primary_border_color=T['accent'],
        button_primary_shadow='none', button_secondary_shadow='none',
        button_secondary_background_fill=T['surface'],
        button_secondary_background_fill_hover=T['raised'],
        button_secondary_text_color=T['accent_text'], button_secondary_text_color_hover=T['accent_hover'],
        button_secondary_border_color=T['border_strong'],
        button_large_radius='8px', button_small_radius='8px',
        checkbox_label_background_fill=T['surface_alt'],
        checkbox_label_background_fill_hover=T['raised'],
        checkbox_label_background_fill_selected=T['accent_tint'],
        checkbox_label_text_color=T['text'],
        checkbox_label_text_color_selected=T['accent_text'],
        checkbox_background_color=T['surface_alt'],
        checkbox_background_color_selected=T['accent'],
        checkbox_border_color=T['border_strong'], checkbox_border_color_selected=T['accent'],
        checkbox_label_border_color=T['border'],
        checkbox_label_shadow='none',
        slider_color=T['accent'], loader_color=T['accent'],
        table_even_background_fill=T['surface'], table_odd_background_fill=T['surface_alt'],
        table_border_color=T['border'], table_text_color=T['text'],
        accordion_text_color=T['text'],
        link_text_color=T['accent_text'], link_text_color_hover=T['accent_hover'],
        code_background_fill=T['surface_alt'],
        color_accent=T['accent'], color_accent_soft=T['accent_tint'],
        error_background_fill=RISK['alto'][2], error_border_color=RISK['alto'][0],
        error_text_color=RISK['alto'][1], error_icon_color=RISK['alto'][0],
        stat_background_fill=T['accent'],
        shadow_drop='none', shadow_spread='0px',
    )
    base = gr.themes.Base(
        primary_hue='cyan', neutral_hue='slate',
        font=[gr.themes.GoogleFont('IBM Plex Sans'), 'Segoe UI', 'system-ui', 'sans-serif'],
        font_mono=[gr.themes.GoogleFont('JetBrains Mono'), 'Cascadia Mono', 'Consolas', 'monospace'],
        text_size=gr.themes.sizes.text_md, radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_md,
    )
    # Mismo tema oscuro con independencia del modo del sistema operativo. Solo se pasan las
    # claves que existen en esta versión de Gradio (las *_dark no existen para radios ni sombras).
    valid = set(inspect.signature(base.set).parameters)
    p = {k: v for k, v in p.items() if k in valid}
    return base.set(**p, **{k + '_dark': v for k, v in p.items() if k + '_dark' in valid})


_R = {k: v for k, v in RISK.items()}
CSS = f"""
:root{{--k-accent:{T['accent']};--k-accent-hover:{T['accent_hover']};--k-accent-text:{T['accent_text']};
--k-text:{T['text']};--k-muted:{T['text_muted']};--k-subtle:{T['text_subtle']};--k-border:{T['border']};
--k-border-strong:{T['border_strong']};--k-surface:{T['surface']};--k-alt:{T['surface_alt']};
--k-raised:{T['raised']};--k-tint:{T['accent_tint']};--k-bg:{T['bg']};--k-on-accent:{T['on_accent']};
--k-medio-fill:{_R['medio'][0]};--k-medio-text:{_R['medio'][1]};--k-medio-tint:{_R['medio'][2]};
--k-mono:{MONO};color-scheme:dark}}
/* Fondo: brillo cian muy tenue en la parte superior */
body,gradio-app{{background:radial-gradient(1100px 420px at 15% -8%,rgba(34,211,238,.10),transparent 70%),
  radial-gradient(900px 380px at 95% -12%,rgba(129,140,248,.08),transparent 70%),var(--k-bg)!important;
  background-attachment:fixed!important}}
/* overflow:clip recorta igual que hidden pero no crea un contenedor de scroll: el panel de pasos puede ser sticky */
.gradio-container{{max-width:min(1440px,100%)!important;min-width:0!important;margin:auto!important;padding:16px 24px!important;
  font-variant-numeric:tabular-nums;overflow:clip!important;background:transparent!important}}
.gradio-container footer{{display:none!important}}
/* gr.HTML añade 10px 12px de relleno: la cabecera, la franja KPI y los avisos se alinean con el resto */
.gradio-container .html-container:has(#k-header),.gradio-container .html-container:has(.k-kpis),
.gradio-container .html-container:has(.k-empty),.gradio-container .html-container:has(.k-stale-note){{padding:0!important}}
/* Cabecera */
#k-header{{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:4px 0 14px;border-bottom:1px solid var(--k-border)}}
#k-header .k-logo{{width:30px;height:30px;border-radius:8px;display:grid;place-items:center;color:var(--k-on-accent);
  background:linear-gradient(135deg,var(--k-accent),#818CF8);font-weight:700;font-size:16px}}
#k-header h1{{font-size:22px;line-height:28px;font-weight:600;margin:0;color:var(--k-text);letter-spacing:-.01em}}
#k-header p{{font-size:13px;line-height:18px;color:var(--k-muted);margin:0}}
#k-header .k-chip{{margin-left:auto;font:500 12px/20px var(--k-mono);color:var(--k-accent-text);background:var(--k-tint);
  border:1px solid rgba(34,211,238,.35);border-radius:999px;padding:2px 10px}}
/* Franja de estado (KPI) */
.k-kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:14px 0 4px}}
.k-kpi{{position:relative;background:var(--k-surface);border:1px solid var(--k-border);border-radius:10px;padding:12px 16px;
  font-size:12px;line-height:18px;color:var(--k-muted);text-transform:none;overflow:hidden}}
.k-kpi::before{{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--k-accent);opacity:.85}}
.k-kpi b{{display:block;font:600 26px/32px var(--k-mono);color:var(--k-text);margin:4px 0 2px;overflow-wrap:anywhere;letter-spacing:-.02em}}
.k-kpi b.k-dim{{color:var(--k-subtle);font-size:18px}}
.k-kpi small{{color:var(--k-subtle);font:400 12px/16px var(--k-mono)}}
.k-kpi .k-badge{{margin-left:6px;vertical-align:middle}}
/* Navegación por pasos: fija al hacer scroll */
#workspace{{align-items:flex-start!important}}
#k-steps{{background:var(--k-alt);border:1px solid var(--k-border);border-radius:10px;padding:12px;
  position:sticky!important;top:16px;align-self:flex-start!important;gap:2px!important;z-index:50;
  max-height:calc(100vh - 32px);overflow-y:auto}}
#k-steps h3{{font:600 12px/16px var(--k-mono);color:var(--k-subtle);margin:0 0 6px;text-transform:uppercase;letter-spacing:.08em}}
#k-steps button{{justify-content:flex-start!important;text-align:left!important;min-height:44px!important;
  border:0!important;border-left:3px solid transparent!important;border-radius:8px!important;
  background:transparent!important;color:var(--k-text)!important;font-weight:500!important;
  box-shadow:none!important;padding:8px 12px!important;font-family:var(--k-mono)!important;font-size:14px!important}}
#k-steps button:hover:not(:disabled){{background:var(--k-raised)!important}}
#k-steps button.is-active{{background:var(--k-tint)!important;border-left-color:var(--k-accent)!important;
  color:var(--k-accent-text)!important;font-weight:600!important}}
#k-steps button:disabled{{color:var(--k-subtle)!important;cursor:not-allowed;background:transparent!important;opacity:1!important}}
#k-steps .k-step-state{{font-size:12px;line-height:16px;color:var(--k-subtle);padding:0 0 6px 15px;margin-top:-2px}}
#k-steps .k-step-state :is(p,span,div){{margin:0;font-size:12px!important;color:var(--k-subtle)!important}}
#k-steps .k-side-note p,#k-steps .k-side-note li{{font-size:12px;line-height:18px;color:var(--k-subtle)}}
#worktabs>.tab-nav,#worktabs>div>.tab-nav,#worktabs>.tab-wrapper,#worktabs>div>.tab-wrapper{{display:none!important}}
/* PerformanceVector (vista Resultados de RapidMiner) */
.k-pv{{background:var(--k-surface);border:1px solid var(--k-border);border-radius:10px;padding:14px 16px}}
.k-pv-title{{font:600 13px/18px var(--k-mono);color:var(--k-accent-text);margin-bottom:10px}}
.k-pv-grid{{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:16px;align-items:start}}
.k-pv table{{border-collapse:collapse;width:100%;font:13px/18px var(--k-mono)}}
.k-pv :is(th,td){{border:1px solid var(--k-border);padding:8px 10px;text-align:right}}
.k-pv thead th{{background:var(--k-alt);color:var(--k-muted);font-weight:600}}
.k-pv thead th:first-child,.k-pv tbody th{{text-align:left;color:var(--k-muted);font-weight:500;background:var(--k-alt)}}
.k-pv td.k-pv-ok{{color:var(--k-text);font-weight:600}}
.k-pv td.k-pv-fp{{color:{_R['medio'][1]};background:{_R['medio'][2]};font-weight:600}}
.k-pv td.k-pv-fn{{color:{_R['alto'][1]};background:{_R['alto'][2]};font-weight:600}}
.k-pv td.k-pv-cp,.k-pv .k-pv-recall td{{color:var(--k-accent-text)}}
.k-pv-stats{{display:grid;grid-template-columns:1fr 1fr;gap:6px 14px}}
.k-pv-stats div{{display:flex;justify-content:space-between;gap:8px;border-bottom:1px dashed var(--k-border);padding:4px 0;font-size:12px;color:var(--k-muted)}}
.k-pv-stats b{{font:600 13px/18px var(--k-mono);color:var(--k-text)}}
.k-pv-note{{margin:10px 0 0;font-size:12px;line-height:18px;color:var(--k-subtle)}}
@media (max-width:900px){{.k-pv-grid{{grid-template-columns:1fr}}}}
/* Botón "Siguiente paso" al final de cada pestaña */
.k-next-row{{justify-content:flex-end!important;margin-top:8px}}
.k-next{{max-width:340px!important;margin-left:auto!important;border:1px solid var(--k-accent)!important;
  background:var(--k-tint)!important;color:var(--k-accent-text)!important;font-family:var(--k-mono)!important}}
.k-next:hover:not(:disabled){{background:var(--k-accent)!important;color:var(--k-on-accent)!important}}
.k-next:disabled{{border-color:var(--k-border)!important;background:transparent!important;color:var(--k-subtle)!important;opacity:1!important}}
/* Botones secundarios con borde visible (Gradio 6 no lo dibuja por defecto) */
.gradio-container button.secondary:not(#k-steps button):not(.k-next){{border:1px solid var(--k-border-strong)!important;background:var(--k-surface)!important}}
.gradio-container button.secondary:not(#k-steps button):not(.k-next):hover:not(:disabled){{border-color:var(--k-accent)!important;background:var(--k-raised)!important}}
/* Botón primario con brillo sutil */
.gradio-container button.primary{{box-shadow:0 0 0 1px rgba(34,211,238,.25),0 6px 24px -10px rgba(34,211,238,.55)!important;font-weight:600!important}}
.gradio-container button.primary:disabled{{background:var(--k-raised)!important;color:var(--k-subtle)!important;box-shadow:none!important}}
/* Resultado principal de cada paso. Gradio aplica elem_classes al bloque y a .prose:
   el contenedor lleva la tarjeta y el interior se neutraliza. */
.block.k-result{{background:linear-gradient(180deg,rgba(34,211,238,.05),transparent 120px),var(--k-surface)!important;
  border:1px solid var(--k-border)!important;border-left:3px solid var(--k-accent)!important;border-radius:10px!important;padding:16px 20px!important}}
.prose.k-result{{border:0!important;padding:0!important;background:transparent!important}}
.block.k-result.is-stale{{border-left-color:var(--k-medio-fill)!important;opacity:.7}}
.k-stale-note{{color:var(--k-medio-text);background:var(--k-medio-tint);border:1px solid rgba(251,191,36,.35);border-radius:8px;padding:8px 12px;font-size:13px}}
.gradio-container .prose strong{{color:var(--k-text)}}
/* Distintivos de riesgo */
.k-badge{{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:2px 10px;
  font:600 12px/20px var(--k-mono);white-space:nowrap}}
.k-badge::before{{content:"";width:7px;height:7px;border-radius:50%;background:currentColor;box-shadow:0 0 8px currentColor}}
.k-bajo{{color:{_R['bajo'][1]};background:{_R['bajo'][2]}}}.k-medio{{color:{_R['medio'][1]};background:{_R['medio'][2]}}}
.k-alto{{color:{_R['alto'][1]};background:{_R['alto'][2]}}}.k-incierto{{color:{_R['incierto'][1]};background:{_R['incierto'][2]}}}
.k-sin_dato{{color:{_R['sin_dato'][1]};background:{_R['sin_dato'][2]}}}
/* Ayuda contextual */
.k-help,.k-help p,.k-help li{{font-size:13px;line-height:20px;color:var(--k-muted);max-width:72ch}}
.k-lead p{{color:var(--k-muted);font-size:15px;line-height:23px;max-width:72ch;margin-top:4px}}
/* Estado vacío */
.k-empty{{border:1px dashed var(--k-border-strong);border-radius:10px;padding:24px;color:var(--k-muted);text-align:center;
  background:repeating-linear-gradient(135deg,transparent 0 10px,rgba(34,211,238,.03) 10px 20px),var(--k-surface);font-size:14px}}
/* Pestañas: estado activo en el acento */
.gradio-container [role=tab][aria-selected=true],.gradio-container .tab-nav button.selected{{color:var(--k-accent-text)!important;font-weight:600}}
.gradio-container [role=tab][aria-selected=true]::after,.gradio-container .tab-nav button.selected::after{{background:var(--k-accent)!important}}
/* Tablas: Gradio mide columnas con una tabla invisible en posición absoluta que se salía de su caja
   y daba scroll horizontal a todo el acordeón; se recorta a su contenedor (la tabla visible conserva su scroll). */
.gradio-container .table-wrap{{overflow:clip!important}}
/* Tablas: cifras en monoespaciada, encabezados en sans */
.gradio-container .table-wrap :is(td,td span,td input){{font-family:var(--k-mono)!important;font-size:13px!important;font-variant-numeric:tabular-nums}}
.gradio-container .table-wrap :is(th,th span){{font-family:var(--font)!important;font-weight:600!important;color:var(--k-text)}}
/* Tablas dentro de textos (interpretación del modelo) */
.gradio-container .prose table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}
.gradio-container .prose :is(th,td){{border:1px solid var(--k-border)!important;padding:6px 12px!important}}
.gradio-container .prose td{{font-family:var(--k-mono)}}
.gradio-container .prose th{{background:var(--k-alt);font-weight:600}}
.gradio-container .prose code{{background:var(--k-alt);color:var(--k-accent-text);border:1px solid var(--k-border);border-radius:4px;padding:0 4px}}
/* Títulos de grupo en la ficha manual */
.gradio-container .k-group-title{{padding:8px 12px!important;background:var(--k-alt)!important}}
.gradio-container .k-group-title h3{{margin:0!important;font:600 12px/16px var(--k-mono)!important;color:var(--k-subtle)!important;
  text-transform:uppercase;letter-spacing:.08em}}
/* Texto largo */
.gradio-container .prose p,.gradio-container .prose li{{max-width:72ch;line-height:1.55}}
.gradio-container h2{{font-size:20px!important;line-height:26px!important;font-weight:600!important;margin-bottom:0!important;letter-spacing:-.01em}}
.gradio-container h3{{font-size:16px!important;line-height:22px!important;font-weight:600!important}}
#k-footer{{max-width:none!important}}#k-footer p{{font-size:12px;color:var(--k-subtle);text-align:center;max-width:none}}
/* Gráficas: el bloque es la tarjeta. min-width:0 permite que encojan al achicar la ventana
   (los hijos flex no bajan de su contenido por defecto y Plotly nunca recibía el ancho nuevo). */
#workspace>*,#worktabs,#worktabs :is(.tabitem,.column,.row,.form,.block){{min-width:0!important}}
.gradio-container :is(.js-plotly-plot,.plot-container,.svg-container){{max-width:100%!important}}
.gradio-container .js-plotly-plot .modebar{{background:transparent!important}}
/* Foco visible en todo lo interactivo */
.gradio-container :is(button,input,select,textarea,summary,[role=tab],[role=button],[tabindex]):focus-visible{{
  outline:2px solid var(--k-accent)!important;outline-offset:2px}}
@media (prefers-reduced-motion:reduce){{*{{transition:none!important;animation:none!important;scroll-behavior:auto!important}}}}
/* Pantallas estrechas: los pasos pasan a una franja horizontal fija arriba */
@media (max-width:900px){{
  .gradio-container{{padding:12px!important}}
  #workspace{{flex-direction:column!important;align-items:stretch!important}}
  #k-steps{{top:0;width:100%!important;min-width:0!important;display:grid!important;max-height:none;
    background:var(--k-alt)!important;box-shadow:0 8px 20px -8px rgba(0,0,0,.6);
    grid-template-rows:auto auto;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);gap:0 4px!important}}
  #k-steps>:first-child,#k-steps>.k-side-note,#k-steps>:last-child{{display:none!important}}
  #k-steps button{{border-left:0!important;border-bottom:3px solid transparent!important;justify-content:center!important;
    text-align:center!important;padding:8px 4px!important;font-size:13px!important}}
  #k-steps button.is-active{{border-bottom-color:var(--k-accent)!important}}
  #k-steps .k-step-state{{padding:0 0 4px!important;text-align:center}}
  .k-kpis{{grid-template-columns:repeat(auto-fit,minmax(140px,1fr))}}
  #k-header .k-chip{{margin-left:0}}
}}
/* Carga de archivos compacta y en español (Gradio muestra el texto en inglés si el navegador está en inglés) */
.k-upload button .wrap{{font-size:0!important;flex-direction:row!important;gap:10px!important;line-height:1.2}}
.k-upload button .wrap .or{{display:none!important}}
.k-upload button .wrap .icon-wrap{{width:22px!important;height:22px!important;margin:0!important;color:var(--k-accent)}}
.k-upload button .wrap::after{{content:'Arrastra el archivo aquí o haz clic para elegirlo';font-size:14px;color:var(--k-muted)}}
.k-upload{{border-color:var(--k-border-strong)!important}}
/* Barra de herramientas de las gráficas: aparece al pasar el ratón, como en Plotly por defecto (no tapa títulos) */
.js-plotly-plot .modebar-container{{opacity:0;transition:opacity .15s}}
.js-plotly-plot:hover .modebar-container{{opacity:1}}
/* Sub-pestañas de resultados (como las vistas Data / Statistics / Visualizations de RapidMiner) */
.k-subtabs > .tab-wrapper button{{font-family:var(--k-mono);font-size:13px;letter-spacing:.02em}}
.k-subtabs > .tab-wrapper button.selected{{color:var(--k-accent-text)!important}}
"""


# ---------------------------------------------------------------- Plotly ----
PLOTLY_TEMPLATE = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=12, color=T['text_muted']),
    title=dict(font=dict(size=15, color=T['text']), x=0, xanchor='left', xref='paper', pad=dict(l=4)),
    paper_bgcolor=T['surface'], plot_bgcolor=T['surface'],
    colorway=SERIES, margin=dict(l=56, r=24, t=56, b=48), height=340,
    xaxis=dict(gridcolor=T['grid'], linecolor=T['border_strong'], zeroline=False, ticks='outside',
               tickcolor=T['border_strong'], automargin=True, tickfont=dict(family=MONO, size=11)),
    yaxis=dict(gridcolor=T['grid'], linecolor=T['border_strong'], zeroline=False, ticks='outside',
               tickcolor=T['border_strong'], automargin=True, tickfont=dict(family=MONO, size=11)),
    legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom',
                bgcolor='rgba(0,0,0,0)', font=dict(size=12)),
    hoverlabel=dict(bgcolor=T['raised'], bordercolor=T['accent'], font=dict(family=MONO, color=T['text'])),
    modebar=dict(bgcolor='rgba(0,0,0,0)', color=T['text_subtle'], activecolor=T['accent']),
    colorscale=dict(sequential=PLOTLY_SEQ, diverging=PLOTLY_DIV),
))
pio.templates['kori'] = PLOTLY_TEMPLATE
pio.templates.default = 'kori'


def style_plotly(fig, height=None):
    """Normaliza cualquier go.Figure, incluidas las que traen template='plotly_dark'."""
    if isinstance(fig, go.Figure):
        fig.update_layout(template='kori', paper_bgcolor=T['surface'], plot_bgcolor=T['surface'],
                          font=dict(family=FONT, size=12, color=T['text_muted']),
                          modebar=dict(bgcolor='rgba(0,0,0,0)', color=T['text_subtle'], activecolor=T['accent']))
        if height:
            fig.update_layout(height=height)
    return fig


def threshold_line(fig, y, text, axis='y'):
    """Umbral discontinuo en el color de Alerta, con rótulo a la derecha."""
    kw = dict(line_dash='dash', line_color=RISK['alto'][0], line_width=1.25,
              annotation_text=text, annotation_position='right' if axis == 'y' else 'top',
              annotation_font=dict(color=RISK['alto'][1], size=12))
    if axis == 'y':
        fig.add_hline(y=y, **kw)
        fig.update_layout(margin=dict(r=max(84, fig.layout.margin.r or 0)))  # rótulo fuera del área de datos
    else:
        fig.add_vline(x=y, **kw)
    return fig


def risk_marker(levels):
    """Colores y tramas para barras por nivel de riesgo (Plotly)."""
    return dict(color=[RISK[l][0] for l in levels],
                pattern=dict(shape=[HATCH_PLOTLY if l == 'medio' else '' for l in levels],
                             fgcolor=T['surface'], size=6, solidity=.35))


# ------------------------------------------------------------ Matplotlib ----
def _mpl_params(c, series):
    return {
        'font.family': 'sans-serif',
        'font.sans-serif': ['IBM Plex Sans', 'Segoe UI', 'DejaVu Sans'],
        'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 600, 'axes.titlelocation': 'left',
        'axes.titlecolor': c['text'],
        'axes.labelcolor': c['text_muted'], 'axes.edgecolor': c['border_strong'],
        'axes.facecolor': c['surface'], 'figure.facecolor': c['surface'], 'savefig.facecolor': c['surface'],
        'figure.edgecolor': c['surface'], 'savefig.edgecolor': c['surface'],
        'axes.grid': True, 'grid.color': c['grid'], 'grid.linewidth': .8, 'axes.axisbelow': True,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.color': c['text_muted'], 'ytick.color': c['text_muted'],
        'xtick.labelcolor': c['text_muted'], 'ytick.labelcolor': c['text_muted'],
        'text.color': c['text'], 'axes.prop_cycle': mpl.cycler(color=series),
        'legend.frameon': False, 'legend.labelcolor': c['text_muted'],
        'figure.dpi': 110, 'savefig.dpi': 200,
        'figure.figsize': (7.2, 3.6), 'hatch.color': c['surface'], 'hatch.linewidth': .8,
    }


def apply_matplotlib():
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    mpl.rcParams.update(_mpl_params(T, SERIES))
    for name, cols in (('kori_seq', SEQ), ('kori_div', DIV), ('kori_shap', [SHAP_NEG, T['surface_alt'], SHAP_POS]), ('kori_feat', FEAT)):
        mpl.colormaps.register(LinearSegmentedColormap.from_list(name, cols), force=True)


def print_style():
    """Contexto claro para la ficha PDF: `with print_style(): ...` (se imprime sobre papel blanco)."""
    return mpl.rc_context(_mpl_params(PRINT, [PRINT['accent'], PRINT['text_muted']]))


def style_mpl(fig):
    """Para figuras creadas por librerías (SHAP) o antes de importar el tema."""
    fig.set_facecolor(T['surface'])
    for ax in fig.axes:
        ax.set_facecolor(T['surface'])
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=T['text_muted'])
    return fig


def recolor_shap_bars(fig):
    """Waterfall de SHAP no acepta paleta: se recolorean flechas/barras y sus textos."""
    from matplotlib.patches import FancyArrow, Rectangle
    import matplotlib.colors as mc
    shap_red, shap_blue = mc.to_rgb('#ff0051'), mc.to_rgb('#008bfb')
    def close(c, ref):
        return c is not None and sum(abs(a - b) for a, b in zip(mc.to_rgb(c), ref)) < .25
    for ax in fig.axes:
        for p in ax.patches:
            fc = p.get_facecolor()
            if close(fc, shap_red):
                p.set_facecolor(SHAP_POS); p.set_edgecolor(SHAP_POS)
            elif close(fc, shap_blue):
                p.set_facecolor(SHAP_NEG); p.set_edgecolor(SHAP_NEG)
        for t in ax.texts:
            c = t.get_color()
            if close(c, (1, 1, 1)):            # cifras dentro de las barras: texto oscuro sobre relleno claro
                t.set_color(T['on_accent'])
            elif close(c, shap_red):
                t.set_color(RISK['alto'][1])
            elif close(c, shap_blue):
                t.set_color(RISK['bajo'][1])
        for lab in ax.get_yticklabels():
            if close(lab.get_color(), shap_red) or close(lab.get_color(), shap_blue):
                lab.set_color(T['text_muted'])
    return style_mpl(fig)


apply_matplotlib()  # al importar el módulo


# ------------------------------------------------------- distintivos/tabla ----
def badge(level, text=None):
    return f'<span class="k-badge k-{level}">{text or RISK[level][3]}</span>'


def _cell(level):
    return f'background-color:{RISK[level][2]};color:{RISK[level][1]};font-weight:600'


def style_predictions(df):
    """pandas Styler: tinte + texto en Nivel; tinte 'incierto' en conjuntos ambiguos o vacíos."""
    def nivel(v):
        lvl = {'Alerta': 'alto', 'Revisar': 'medio', 'Bajo': 'bajo'}.get(v)
        return _cell(lvl) if lvl else ''
    def conj(v):
        return _cell('incierto') if v in ('Normal, Alerta', 'Vacío') else ''
    st = df.style.map(nivel, subset=['Nivel'])
    cols = [c for c in ('Global', 'Mondrian') if c in df.columns]
    if cols:
        st = st.map(conj, subset=cols)
    return st.format({'P(Alerta)': '{:.1%}'}) if 'P(Alerta)' in df.columns else st


def kpi(title, value, small='', dim=False, extra=''):
    cls = ' class="k-dim"' if dim else ''
    sm = f'<small>{small}</small>' if small else ''
    return f'<div class="k-kpi">{title}{extra}<b{cls}>{value}</b>{sm}</div>'


def empty(text):
    return f'<div class="k-empty">{text}</div>'
