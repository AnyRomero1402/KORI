"""Genera data/ejemplos_para_demo.csv: casos nuevos para 04 Predecir.

Toma 12 días del periodo de prueba (26 sep - 31 dic 2018), que el modelo nunca vio al
entrenar: las 5 alertas reales y 7 días normales repartidos en el periodo. El archivo
solo trae fecha y las 13 variables predictoras (sin PM2.5 ni etiqueta), como un caso nuevo.
Uso: python src/crear_ejemplos_demo.py
"""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import FEATURES, load_daily  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    dates, x, y, _ = load_daily(ROOT / 'data' / 'datos_diarios.csv')
    start = int(len(y) * .80)
    test = list(range(start, len(y)))
    alerts = [i for i in test if y[i] == 1]
    normal = [i for i in test if y[i] == 0]
    step = max(1, len(normal) // 7)
    chosen = sorted(alerts + normal[::step][:7])
    out = ROOT / 'data' / 'ejemplos_para_demo.csv'
    with out.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fecha', *FEATURES])
        for i in chosen:
            w.writerow([dates[i], *['' if v != v else round(float(v), 4) for v in x[i]]])
    print(f'{len(chosen)} días ({len(alerts)} alertas reales) -> {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
