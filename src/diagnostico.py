"""Diagnóstico del entorno de KORI-XER Studio: versiones y prueba rápida de SHAP.
Uso (desde la carpeta del proyecto):  .venv\\Scripts\\python.exe src\\diagnostico.py
"""
import importlib
import platform
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

print('Python', platform.python_version(), '|', sys.executable)
for name in ['numpy', 'pandas', 'sklearn', 'shap', 'numba', 'llvmlite', 'gradio', 'plotly', 'matplotlib', 'joblib']:
    try:
        m = importlib.import_module(name)
        print(f'  {name:<11} {getattr(m, "__version__", "?")}')
    except Exception as e:  # noqa: BLE001
        print(f'  {name:<11} NO DISPONIBLE -> {type(e).__name__}: {e}')

print('\nSHAP que usa la app (src/kori_shap.py, NumPy, no necesita las DLL de shap)...')
try:
    import numpy as np
    import joblib
    import kori_shap as KS
    from prepare_data import load_daily
    _, x, y, _ = load_daily(ROOT / 'data' / 'datos_diarios.csv')
    m = joblib.load(ROOT / 'models' / 'bosque.joblib')
    imp, rf = m.named_steps['imputer'], m.named_steps['model']
    a = int(len(y) * .6)
    v, base = KS.tree_shap(rf, imp.transform(x[a:a + 3]), imp.transform(x[:a])[:50])
    print('  OK: SHAP para árboles funciona, forma', v.shape, '| base', round(base, 4))
    f = lambda z: rf.predict_proba(np.asarray(z, float))[:, 1]
    v2, _ = KS.permutation_shap(f, imp.transform(x[a:a + 2]), imp.transform(x[:12]), n_permutations=2)
    print('  OK: SHAP por permutaciones funciona, forma', v2.shape)
    print('\nTodo listo: la app puede calcular SHAP en este equipo.')
except Exception:  # noqa: BLE001
    print('  FALLÓ. Copie todo este texto y envíelo:')
    traceback.print_exc()
