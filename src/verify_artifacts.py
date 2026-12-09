"""Auditoría de consistencia entre las métricas de prueba, los modelos y el CSV."""
import csv,json,sys
from pathlib import Path
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix,f1_score
from prepare_data import FEATURES,load_daily
ROOT=Path(__file__).resolve().parents[1]
meta=json.loads((ROOT/'results'/'metricas.json').read_text(encoding='utf-8'))
config=json.loads((ROOT/'models'/'config.json').read_text(encoding='utf-8'))
dates,X,y,extra=load_daily(ROOT/'data'/'datos_diarios.csv')
assert len(dates)==meta['dataset']['days_kept']==321
assert int(y.sum())==meta['dataset']['risk_days']==23
assert 'PM2_5' not in FEATURES and 'pm25_media' not in FEATURES
start=int(len(y)*.8)
assert len(y[start:])==65
model=joblib.load(ROOT/'models'/'bosque.joblib')
p=model.predict_proba(X[start:])[:,1]
pred=p>=float(config['threshold'])
cm=confusion_matrix(y[start:],pred,labels=[0,1]).tolist()
assert cm==meta['metrics']['bosque']['confusion'],(cm,meta['metrics']['bosque']['confusion'])
assert abs(f1_score(y[start:],pred,average='macro')-meta['metrics']['bosque']['f1_macro'])<1e-12
with open(ROOT/'results'/'predicciones_prueba.csv',encoding='utf-8') as f:
 predictions=list(csv.DictReader(f))
assert len(predictions)==65
assert abs(float(predictions[0]['p_alerta'])-p[0])<1e-6
for filename in ['matriz_absoluta.png','matriz_normalizada.png','shap_estabilidad_bosque.png','shap_estabilidad_arbol.png']:
 assert (ROOT/'results'/'figures'/filename).stat().st_size>1000
print('OK: 321 días, 23 alertas, 65 pruebas; matriz, F1, artefactos y etiquetas consistentes.')
