"""Agregación diaria de medidas de 10 minutos; no incluye la variable objetivo en X."""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import csv
import math
import numpy as np

THRESHOLD_PM25 = 15.0  # Referencia OMS (2021), promedio de 24 h, no regla legal local
MIN_PM25_SAMPLES = 120  # al menos 20 de 24 horas con observaciones válidas
FEATURES = [
    'o3_media', 'co_media', 'no2_media', 'so2_media',
    'temperatura_media', 'humedad_media', 'rocio_medio', 'presion_media',
    'radiacion_media', 'precipitacion_acumulada', 'velocidad_viento_media',
    'direccion_viento_sin', 'direccion_viento_cos'
]
RAW_TO_FEAT = {
    'O3': 'o3_media', 'CO': 'co_media', 'NO2': 'no2_media', 'SO2': 'so2_media',
    'TEMPAIRE_AV':'temperatura_media', 'HR_AV':'humedad_media',
    'DP_AV':'rocio_medio', 'PATM_AV':'presion_media',
    'RADGLOBAL_AV':'radiacion_media', 'PRECIP_SUM':'precipitacion_acumulada',
    'WINDSPEED_AV':'velocidad_viento_media'
}
LIMITS = {
    'PM2_5':(0,1000), 'O3':(0,1000), 'CO':(0,100), 'NO2':(0,1000),
    'SO2':(0,1000), 'TEMPAIRE_AV':(-40,55), 'HR_AV':(0,100),
    'DP_AV':(-50,50), 'PATM_AV':(500,1100), 'RADGLOBAL_AV':(0,2000),
    'PRECIP_SUM':(0,100), 'WINDSPEED_AV':(0,80), 'WINDDIR_AV':(0,360)
}

def number(s, name):
    try: v=float(s)
    except (ValueError,TypeError): return float('nan')
    low, high = LIMITS.get(name, (-float('inf'),float('inf')))
    if not math.isfinite(v) or v < low or v > high:
        return float('nan')
    return v

def prepare(raw_path, daily_path):
    by_day=defaultdict(lambda:defaultdict(list))
    n_rows=0
    days_seen=set()
    with open(raw_path,encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            date=row['fecha_hora'][:10]
            days_seen.add(date)
            n_rows += 1
            for c in ['PM2_5',*RAW_TO_FEAT,'WINDDIR_AV']:
                v=number(row.get(c),c)
                if math.isfinite(v): by_day[date][c].append(v)
    items=[]
    for date,cols in sorted(by_day.items()):
        n=len(cols['PM2_5'])
        if n < MIN_PM25_SAMPLES: continue
        entry={'fecha':date,'pm25_media':round(float(np.mean(cols['PM2_5'])),6),
               'pm25_n':n,'alerta':int(np.mean(cols['PM2_5'])>THRESHOLD_PM25)}
        for c,feat in RAW_TO_FEAT.items():
            v=cols[c]
            if v:
                entry[feat]=float(np.sum(v) if c == 'PRECIP_SUM' else np.mean(v))
            else: entry[feat]=''
        wind=cols['WINDDIR_AV']
        entry['direccion_viento_sin']=float(np.mean(np.sin(np.deg2rad(wind)))) if wind else ''
        entry['direccion_viento_cos']=float(np.mean(np.cos(np.deg2rad(wind)))) if wind else ''
        items.append(entry)
    out=Path(daily_path); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['fecha','pm25_media','pm25_n','alerta',*FEATURES]); w.writeheader(); w.writerows(items)
    return {'original_n':n_rows,'days_raw':len(days_seen),'days_kept':len(items),
            'days_removed':len(days_seen)-len(items), 'risk_days':sum(x['alerta'] for x in items)}

def load_daily(file):
    dates=[]; vals=[]; labels=[]; extra=[]
    with open(file,encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            dates.append(r['fecha']); vals.append([float(r[k]) if r[k] else float('nan') for k in FEATURES]);
            labels.append(int(r['alerta'])); extra.append(r)
    return dates,np.asarray(vals,float),np.asarray(labels,int),extra
