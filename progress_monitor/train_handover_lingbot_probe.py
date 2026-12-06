#!/usr/bin/env python3
"""Train a Handover linear probe on frozen LingBot vision prefix features."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

CLASSES=['P0','P1','P2','P3','P4']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',required=True,type=Path)
    p.add_argument('--split',default='outputs/progress_monitor_baseline_v1/split.json',type=Path)
    p.add_argument('--output',default='outputs/progress_monitor_lingbot_v1',type=Path)
    a=p.parse_args();spec=json.loads(a.split.read_text());data={}; provenance=None
    for name,folder in [('train','train'),('validation','val'),('test','test')]:
        xs=[];ys=[]
        for ep in spec['episodes'][name]:
            file=a.features/folder/('episode_%03d.npz'%ep)
            with np.load(file) as z:
                if int(z['episode_index'])!=ep or str(z['split'])!=folder:raise ValueError('Wrong episode/split: '+str(file))
                meta=json.loads(str(z['metadata_json']))
                current={key:meta[key] for key in ('checkpoint','qwen','camera_order','preprocessing','frame_stride','task_instructions')}
                if provenance is None: provenance=current
                elif current!=provenance: raise ValueError('Inconsistent feature provenance: '+str(file))
                phase=z['phase'];mask=z['feature_valid'] & z['valid'] & ~z['overlap'] & (phase>=0) & (phase<5)
                xx=z['features_vision'][mask].astype(np.float32); yy=phase[mask].astype(int)
                if not np.isfinite(xx).all() or len(xx)==0:raise ValueError('Missing or nonfinite features: '+str(file))
                xs.append(xx);ys.append(yy)
        data[name]=(np.concatenate(xs),np.concatenate(ys))
    scaler=StandardScaler().fit(data['train'][0]); x=scaler.transform(data['train'][0]);y=data['train'][1]
    if set(y)!=set(range(5)):raise ValueError('Training set does not cover all phases')
    clf=LogisticRegression(class_weight='balanced',C=.1,max_iter=1000,random_state=spec['seed']);clf.fit(x,y)
    result={'classes':CLASSES,'features':str(a.features.resolve()),'split':spec,
            'provenance':provenance,'note':'Draft labels; 1 Hz sampling if frame_stride=10; not recovery or OOD evaluation.'}
    for part in ('validation','test'):
        xx,yy=data[part];prob=clf.predict_proba(scaler.transform(xx));pred=clf.classes_[prob.argmax(axis=1)]
        result[part]={'count':len(yy),'confusion_matrix':confusion_matrix(yy,pred,labels=range(5)).tolist(),
            'classification_report':classification_report(yy,pred,labels=range(5),target_names=CLASSES,zero_division=0,output_dict=True),
            'high_confidence_errors_at_0_9':int(((prob.max(axis=1)>=.9)&(pred!=yy)).sum())}
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'model.joblib').exists() or (a.output/'metrics.json').exists():raise ValueError('Output exists; refusing to overwrite')
    joblib.dump({'scaler':scaler,'classifier':clf,'classes':CLASSES,'split':spec},a.output/'model.joblib')
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Saved probe and metrics in',a.output)

if __name__=='__main__':main()
