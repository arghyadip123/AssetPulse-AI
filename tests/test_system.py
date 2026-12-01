import os,tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app import main
from app.model import FEATURES,generate
class SystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();main.DB=Path(cls.temp.name)/'test.db';cls.context=TestClient(main.api);cls.c=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):cls.context.__exit__(None,None,None);cls.temp.cleanup()
    def asset(self):return self.c.get('/api/assets').json()[0]
    def values(self):return {k:self.asset()[k] for k in FEATURES}
    def test_static_health(self):
        self.assertEqual(self.c.get('/').status_code,200);self.assertEqual(self.c.get('/app.js').status_code,200);self.assertEqual(self.c.get('/api/health').json()['status'],'ready')
    def test_model_split(self):
        m=self.c.get('/api/model').json();self.assertEqual(sum(v['assets'] for v in m['split'].values()),90);self.assertEqual(sum(v['rows'] for v in m['split'].values()),9000);self.assertGreater(m['test']['roc_auc'],.5)
    def test_prediction_and_validation(self):
        v=self.values();p=self.c.post('/api/predict',json=v).json();self.assertTrue(0<=p['risk']<=1);self.assertEqual(len(p['explanations']),7);self.assertEqual(self.c.post('/api/predict',json={**v,'vibration':-1}).status_code,422)
    def test_history_and_manual(self):
        aid=self.asset()['id'];n=self.c.get('/api/overview').json()['readings'];r=self.c.post('/api/readings',json={'asset_id':aid,**self.values()});self.assertEqual(r.status_code,200);self.assertEqual(self.c.get('/api/overview').json()['readings'],n+1);self.assertEqual(self.c.get(f'/api/assets/{aid}/history').json()[-1]['source'],'manual');self.assertEqual(self.c.get('/api/assets/unknown/history').status_code,404)
    def test_simulate_and_alert(self):
        self.assertEqual(self.c.post('/api/simulate?scenario=stress').json()['added'],12);a=self.c.get('/api/alerts').json();self.assertTrue(a);self.assertEqual(self.c.post(f"/api/alerts/{a[0]['id']}/ack").status_code,200);self.assertTrue(next(x for x in self.c.get('/api/alerts').json() if x['id']==a[0]['id'])['ack'])
    def test_work_order(self):
        r=self.c.post('/api/work-orders',json={'asset_id':self.asset()['id'],'title':'Inspect motor','priority':'high'});self.assertEqual(r.status_code,200);i=r.json()['id'];self.assertEqual(self.c.post(f'/api/work-orders/{i}/close').status_code,200);self.assertEqual(next(x for x in self.c.get('/api/work-orders').json() if x['id']==i)['status'],'closed')
    def test_import_atomic_export(self):
        aid=self.asset()['id'];v=self.values();header=','.join(['asset_id',*FEATURES]);row=','.join([aid,*[str(v[k]) for k in FEATURES]]);bad=row.replace(aid,'unknown');n=self.c.get('/api/overview').json()['readings'];self.assertEqual(self.c.post('/api/import',json={'csv':header+'\n'+row+'\n'+bad}).status_code,422);self.assertEqual(self.c.get('/api/overview').json()['readings'],n);self.assertEqual(self.c.post('/api/import',json={'csv':header+'\n'+row}).json()['added'],1);export=self.c.get('/api/export');self.assertEqual(export.status_code,200);self.assertIn('risk,status,anomaly',export.text)
    def test_cross_origin_mutation(self):
        self.assertEqual(self.c.post('/api/simulate',headers={'Origin':'https://untrusted.example'}).status_code,403)
    def test_data_generation(self):
        self.assertTrue(generate(42,3,20).equals(generate(42,3,20)))
if __name__=='__main__':unittest.main()
