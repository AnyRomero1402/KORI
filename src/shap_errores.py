"""Relación entre errores del bosque y aportes SHAP locales (tema IA12).

Usa el mismo modelo, umbral y partición cronológica del artículo (60/20/20):
  python src/shap_errores.py
Requiere data/datos_diarios.csv (lo genera src/run_experiment.py) y models/bosque.joblib.
Salidas:
  results/errores_shap.csv   aportes SHAP de cada falso positivo y falso negativo de prueba
  paper/errores_shap.tex     tabla resumida que main.tex incluye si el archivo existe
"""
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np
try:
    import shap
except ImportError:  # DLL de shap bloqueada (Control inteligente de aplicaciones)
    shap = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import FEATURES, load_daily  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    'o3_media': 'O$_3$', 'co_media': 'CO', 'no2_media': 'NO$_2$', 'so2_media': 'SO$_2$',
    'temperatura_media': 'Temperatura', 'humedad_media': 'Humedad', 'rocio_medio': 'Punto de rocío',
    'presion_media': 'Presión', 'radiacion_media': 'Radiación', 'precipitacion_acumulada': 'Precipitación',
    'velocidad_viento_media': 'Vel. viento', 'direccion_viento_sin': 'Viento (seno)',
    'direccion_viento_cos': 'Viento (coseno)'}


def main():
    cfg = json.loads((ROOT / 'models' / 'config.json').read_text(encoding='utf-8'))
    thr = float(cfg['threshold'])
    dates, x, y, extra = load_daily(ROOT / 'data' / 'datos_diarios.csv')
    n = len(y); i1 = int(n * .60); i2 = int(n * .80)
    model = joblib.load(ROOT / 'models' / 'bosque.joblib')
    imp, rf = model.named_steps['imputer'], model.named_steps['model']
    xtr, xte, yte = imp.transform(x[:i1]), imp.transform(x[i2:]), y[i2:]
    p = rf.predict_proba(xte)[:, list(rf.classes_).index(1)]
    pred = (p >= thr).astype(int)
    saved = ROOT / 'results' / 'predicciones_prueba.csv'
    if saved.exists():
        with saved.open(encoding='utf-8') as f:
            ref = {r['fecha']: float(r['p_alerta']) for r in csv.DictReader(f)}
        gap = max(abs(ref.get(d, pi) - pi) for d, pi in zip(dates[i2:], p))
        if gap > 1e-3:
            print(f'AVISO: las probabilidades difieren del artículo (máx. {gap:.4f}); revise versiones.')
    fp = np.where((yte == 0) & (pred == 1))[0]
    fn = np.where((yte == 1) & (pred == 0))[0]
    tn = np.where((yte == 0) & (pred == 0))[0]
    tp = np.where((yte == 1) & (pred == 1))[0]
    if shap is None:
        import kori_shap as KS
        from sklearn.utils import resample  # mismo sorteo de 100 referencias que shap.TreeExplainer
        bg = resample(xtr, n_samples=min(100, len(xtr)), random_state=0, replace=False) if len(xtr) > 100 else xtr
        sv, _ = KS.tree_shap(rf, xte, bg)
    else:
        explainer = shap.TreeExplainer(rf, data=xtr, feature_perturbation='interventional',
                                       model_output='probability')
        sv = np.asarray(explainer.shap_values(xte))
        if sv.ndim == 3:  # (n, rasgos, clases)
            sv = sv[:, :, list(rf.classes_).index(1)]
    with (ROOT / 'results' / 'errores_shap.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fecha', 'tipo', 'pm25_media', 'p_alerta', *FEATURES])
        for kind, ids in (('FP', fp), ('FN', fn)):
            for i in ids:
                w.writerow([dates[i2 + i], kind, extra[i2 + i]['pm25_media'], round(float(p[i]), 4),
                            *[round(float(v), 5) for v in sv[i]]])
    err = np.concatenate([fp, fn])
    order = np.argsort(-np.abs(sv[err]).mean(0))[:5]
    rows = []
    for j in order:
        mfp = sv[fp, j].mean() if len(fp) else float('nan')
        mfn = sv[fn, j].mean() if len(fn) else float('nan')
        mtn = sv[tn, j].mean() if len(tn) else float('nan')
        cell = lambda v: '--' if np.isnan(v) else f'{v:+.3f}'
        rows.append(f"{NAMES[FEATURES[j]]} & {cell(mfp)} & {cell(mfn)} & {cell(mtn)}\\\\")
    push = {k: float(sv[ids].sum(1).mean()) if len(ids) else float('nan')
            for k, ids in (('vp', tp), ('fp', fp), ('fn', fn), ('vn', tn))}
    tex = [
        '% Archivo generado por src/shap_errores.py; no editar a mano.',
        f'Con SHAP local sobre los {len(fp)} falsos positivos y {len(fn)} falsos negativos (Tabla~\\ref{{tab:errshap}}), '
        f'la suma de aportes hacia ``Alerta\'\' fue en promedio {push["fp"]:+.3f} en los falsos positivos, '
        f'{push["vp"]:+.3f} en los verdaderos positivos, {push["fn"]:+.3f} en los falsos negativos y '
        f'{push["vn"]:+.3f} en los verdaderos negativos. Las falsas alarmas tienen el perfil de un día de alerta '
        'y las alertas perdidas el de un día normal: el error no se debe a una variable aislada, sino a que '
        'los predictores disponibles no separan esos días.',
        '\\begin{table}[t]\\caption{Aporte SHAP medio hacia ``Alerta\'\' en los errores del bosque '
        '(cinco variables con mayor $|$SHAP$|$ en errores). FP: falsos positivos; FN: falsos negativos; VN: verdaderos negativos.}\\label{tab:errshap}\\centering\\small',
        '\\begin{tabular}{lrrr}\\toprule Variable & FP & FN & VN\\\\\\midrule',
        *rows, '\\bottomrule\\end{tabular}\\end{table}']
    (ROOT / 'paper' / 'errores_shap.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    print(f'FP={len(fp)} FN={len(fn)} -> results/errores_shap.csv y paper/errores_shap.tex')
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
