import csv
import json
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from prepare_data import FEATURES,load_daily,THRESHOLD_PM25,MIN_PM25_SAMPLES
from run_experiment import conformal_quantile,conformal_sets,conf_summary

class TestIA12(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates,cls.X,cls.y,cls.rows=load_daily(ROOT/'data'/'datos_diarios.csv')
        cls.out=json.loads((ROOT/'results'/'metricas.json').read_text(encoding='utf-8'))
    def test_target_is_not_feature(self):
        self.assertEqual(len(FEATURES),13)
        self.assertNotIn('pm25_media',FEATURES)
        self.assertNotIn('PM2_5',FEATURES)
    def test_daily_coverage(self):
        self.assertEqual(len(self.rows),321)
        self.assertTrue(all(int(r['pm25_n'])>=120 for r in self.rows))
        self.assertEqual(sum(self.y),23)
        self.assertTrue(all((float(r['pm25_media'])>15)==bool(int(r['alerta'])) for r in self.rows))
    def test_splits_strictly_chronological(self):
        n=len(self.y); a=int(n*.6); b=int(n*.8)
        self.assertTrue(self.dates[a-1]<self.dates[a]<self.dates[b-1]<self.dates[b])
        self.assertEqual((a,b-a,n-b),(192,64,65))
        self.assertEqual((int(sum(self.y[:a])),int(sum(self.y[a:b])),int(sum(self.y[b:]))),(11,7,5))
    def test_conformal_score_and_sets(self):
        y=np.array([0,1,0,1]);p=np.array([.05,.85,.35,.9])
        q=conformal_quantile(y,p,alpha=.25)
        self.assertAlmostEqual(q,.35)
        X=conformal_sets(np.array([.1,.9]),.35)
        self.assertTrue(np.array_equal(X,np.array([[True,False],[False,True]])))
    def test_confusion_and_conformal(self):
        self.assertEqual(self.out['metrics']['bosque']['confusion'],[[49,11],[3,2]])
        self.assertAlmostEqual(self.out['conformal']['test']['empirical_coverage'],61/65)
        self.assertAlmostEqual(self.out['conformal']['test']['coverage_alerta'],1/5)

if __name__=='__main__':unittest.main()
