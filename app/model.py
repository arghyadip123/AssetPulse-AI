"""Reproducible supervised risk estimation and sensor simulation."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve, precision_score,
 recall_score, f1_score, confusion_matrix, brier_score_loss, roc_curve)
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['temperature','vibration','pressure','rpm','current','age_hours','load']
UNITS=['°C','mm/s','bar','rpm','A','h','%']
BOUNDS=[(10,150),(0,30),(0,20),(0,6000),(0,100),(0,100000),(0,100)]
TYPES=['Pump','Motor','Compressor','Fan']

def sensors(rng, n, age, stress, offset=0):
    load=np.clip(rng.normal(65+8*stress,13,n),10,100)
    return pd.DataFrame(dict(temperature=np.clip(48+0.31*load+10*stress+offset+rng.normal(0,5,n),10,145),
      vibration=np.clip(1.3+0.025*load+2.8*stress+rng.normal(0,0.65,n),0.1,28),
      pressure=np.clip(7.1-0.8*stress+rng.normal(0,0.6,n),0.2,20),
      rpm=np.clip(1450+9*load-85*stress+rng.normal(0,100,n),100,6000),
      current=np.clip(7+0.24*load+4*stress+rng.normal(0,2,n),0,100),
      age_hours=np.broadcast_to(age,(n,)),load=load))[FEATURES].round(3)

def generate(seed=42, assets=90, per_asset=100):
    rng=np.random.default_rng(seed); frames=[]
    for a in range(assets):
        stress=np.clip(rng.gamma(1.45,0.7,per_asset)+rng.normal(0,0.22),0,4)
        age=np.clip(rng.uniform(100,13000)+np.arange(per_asset)*12,0,100000)
        df=sensors(rng,per_asset,age,stress,rng.normal(0,3))
        # A stochastic simulated failure label within the next 24 hours; not field data.
        z=(-4.5+0.045*(df.temperature-65)+0.38*(df.vibration-3)+0.19*(7-df.pressure)
           +0.00010*df.age_hours+0.036*(df.current-22)+0.018*(df.load-60)
           +0.65*((df.temperature>90)&(df.vibration>7))+rng.normal(0,.35,per_asset))
        df['failure_24h']=rng.binomial(1,1/(1+np.exp(-z)))
        df['asset_id']=f'SIM-{a+1:03d}'; frames.append(df)
    return pd.concat(frames,ignore_index=True)

def train(directory=None, seed=42):
    directory=Path(directory or ROOT/'artifacts'); directory.mkdir(parents=True,exist_ok=True)
    data=generate(seed); x=data[FEATURES]; y=data.failure_24h
    split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    dev,test=next(split.split(x,y,data.asset_id)); inner=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1)
    tr,va=next(inner.split(x.iloc[dev],y.iloc[dev],data.asset_id.iloc[dev])); tr,va=dev[tr],dev[va]
    candidates={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed)),
      'Random forest':RandomForestClassifier(n_estimators=120,max_depth=9,min_samples_leaf=12,random_state=seed,n_jobs=2),
      'Gradient boosting':HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,l2_regularization=2,random_state=seed)}
    comparisons=[]; models={}
    for name,model in candidates.items():
        model.fit(x.iloc[tr],y.iloc[tr]); p=model.predict_proba(x.iloc[va])[:,1]; models[name]=model
        comparisons.append(dict(model=name,average_precision=float(average_precision_score(y.iloc[va],p)),roc_auc=float(roc_auc_score(y.iloc[va],p))))
    selected=max(comparisons,key=lambda r:r['average_precision'])['model']; model=models[selected]
    vp=model.predict_proba(x.iloc[va])[:,1]; pr,re,th=precision_recall_curve(y.iloc[va],vp)
    # Select threshold on validation only. Test set is untouched until evaluation.
    f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12); threshold=float(th[np.argmax(f)])
    p=model.predict_proba(x.iloc[test])[:,1]; pred=p>=threshold; yt=y.iloc[test]
    normal=x.iloc[tr][y.iloc[tr].to_numpy()==0]; anomaly=IsolationForest(n_estimators=100,contamination=.05,random_state=seed,n_jobs=2).fit(normal)
    refs=x.iloc[tr].median(); baseline=normal.quantile([.05,.95]); fp,tp,_=roc_curve(yt,p); pp,rr,_=precision_recall_curve(yt,p)
    def curve(a,b):
        ix=np.unique(np.linspace(0,len(a)-1,min(100,len(a))).astype(int)); return [[round(float(a[i]),5),round(float(b[i]),5)] for i in ix]
    metrics=dict(dataset='Synthetic sensor observations; simulated 24-hour failure labels',seed=seed,rows=len(data),positives=int(y.sum()),
       split={k:{'rows':len(ix),'assets':int(data.asset_id.iloc[ix].nunique()),'positive_rate':float(y.iloc[ix].mean())} for k,ix in [('train',tr),('validation',va),('test',test)]},
       selected=selected,threshold=threshold,validation=comparisons,test=dict(roc_auc=float(roc_auc_score(yt,p)),average_precision=float(average_precision_score(yt,p)),precision=float(precision_score(yt,pred,zero_division=0)),recall=float(recall_score(yt,pred)),f1=float(f1_score(yt,pred)),brier=float(brier_score_loss(yt,p)),confusion=confusion_matrix(yt,pred,labels=[0,1]).tolist()),
       roc=curve(fp,tp),pr=curve(rr,pp),reference={k:float(refs[k]) for k in FEATURES},normal_ranges={k:[float(baseline[k].iloc[0]),float(baseline[k].iloc[1])] for k in FEATURES})
    joblib.dump({'model':model,'anomaly':anomaly,'metrics':metrics},directory/'bundle.joblib',compress=3)
    (directory/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8'); data.to_csv(directory/'synthetic_training.csv',index=False)
    return metrics

class Predictor:
    def __init__(self,directory=None):
        directory=Path(directory or ROOT/'artifacts')
        if not (directory/'bundle.joblib').exists():train(directory)
        try:self.bundle=joblib.load(directory/'bundle.joblib')
        except Exception:
            train(directory); self.bundle=joblib.load(directory/'bundle.joblib')
        self.model=self.bundle['model']; self.anomaly=self.bundle['anomaly']; self.metrics=self.bundle['metrics']
    def predict(self,values,explain=True):
        row={k:float(values[k]) for k in FEATURES}; frame=pd.DataFrame([row],columns=FEATURES)
        risk=float(self.model.predict_proba(frame)[0,1]); threshold=self.metrics['threshold']; anomaly=float(-self.anomaly.decision_function(frame)[0]); flagged=anomaly>0
        status='critical' if risk>=threshold else 'watch' if risk>=threshold*.55 or flagged else 'normal'
        result={'risk':risk,'status':status,'anomaly':flagged,'anomaly_score':anomaly,'threshold':threshold,'explanations':[],'recommendations':[]}
        if explain:
            variants=[]
            for k in FEATURES: variants.append({**row,k:self.metrics['reference'][k]})
            probs=self.model.predict_proba(pd.DataFrame(variants,columns=FEATURES))[:,1]
            result['explanations']=sorted([{'feature':k,'value':row[k],'reference':self.metrics['reference'][k],'delta':float(risk-probs[i])} for i,k in enumerate(FEATURES)],key=lambda r:abs(r['delta']),reverse=True)
            recommendations={'temperature':'Inspect cooling, lubrication and thermal load.','vibration':'Inspect bearings, alignment and mounting.','pressure':'Inspect seals, leaks and flow restrictions.','rpm':'Review speed control and operating setpoint.','current':'Check electrical load and drive condition.','age_hours':'Review maintenance history and service interval.','load':'Review load profile and operating duty.'}
            result['recommendations']=[recommendations[r['feature']] for r in result['explanations'] if r['delta']>.005][:3] or ['Continue monitoring; verify readings against actual equipment specifications.']
        return result
