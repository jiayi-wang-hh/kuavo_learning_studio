import json,sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, joblib
ROOT=Path('/home/kuavo/jiayi/kuavo_learning_studio');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from kuavo_deploy.utils.precontact_entry import fk_positions
from annotate_handover_progress import Dataset, CAMERAS
normal=Path('/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot');recovery=Path('/media/data/training_data/task4-a_bottle_handover_failure_lerobot/right_hand_drag_and_pick/lerobot');urdf=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']
def load(path):
 groups={}
 for p in (path/'data').glob('**/*.parquet'):
  for row in pq.read_table(p,columns=['episode_index','frame_index','observation.state','action']).to_pylist():groups.setdefault(row['episode_index'],[]).append(row)
 return {ep:sorted(rows,key=lambda v:v['frame_index']) for ep,rows in groups.items()}
n=load(normal);r=load(recovery); ends={ep:rows[-1] for ep,rows in r.items()};print('recovery',len(ends))
model=joblib.load(ROOT/'outputs/progress_monitor_lingbot_v1/model.joblib');s=json.loads((ROOT/'outputs/progress_monitor_baseline_v1/split.json').read_text()); records=[]
def q(row):return np.r_[row['observation.state'][:7],row['observation.state'][8:15]].astype(float)
def fk(row):return np.asarray(fk_positions(urdf,q(row)))
for ep in s['episodes']['validation']:
 path=ROOT/f'outputs/progress_monitor_lingbot_features_v1/val/episode_{ep:03d}.npz'
 with np.load(path) as a:
  valid=a['valid'] & a['feature_valid'] & ~a['overlap']; phase=a['phase'][valid];frames=a['frame_index'][valid];x=a['features_vision'][valid].astype('float32');probs=model['classifier'].predict_proba(model['scaler'].transform(x));pred=probs.argmax(axis=1)
  labels=json.loads((ROOT/f'outputs/handover_progress_five_phase_v5/episode_{ep:06d}.json').read_text()); p2=next(v['start'] for v in labels['segments'] if v['label']=='P2');p2row=n[ep][p2]
  for i in np.flatnonzero((phase==1)&(pred==2)):
   f=int(frames[i]);row=n[ep][f];q0=q(row);xyz=fk(row); matches=[]
   for re,rr in ends.items():
    dq=q0-q(rr);dxyz=xyz-fk(rr);matches.append({'recovery_episode':int(re),'frame':int(rr['frame_index']),'rmse':float(np.sqrt(np.mean(dq*dq))),'left_m':float(np.linalg.norm(dxyz[0])),'right_m':float(np.linalg.norm(dxyz[1]))})
   matches.sort(key=lambda x:x['rmse']); nearest=matches[0]; rr=ends[nearest['recovery_episode']]; dxyz=fk(row)-fk(p2row)
   records.append({'episode':ep,'frame':f,'p2_probability':float(probs[i,2]),'p2_label_start':p2,'normal_state':row['observation.state'],'normal_action':row['action'],'distance_to_nominal_p2_left_m':float(np.linalg.norm(dxyz[0])),'distance_to_nominal_p2_right_m':float(np.linalg.norm(dxyz[1])),'nearest_recovery_terminal':nearest,'nearest_recovery_terminal_state':rr['observation.state'],'nearest_recovery_terminal_action':rr['action'],'recovery_terminal_median_rmse':float(np.median([v['rmse'] for v in matches])),'recovery_terminal_median_left_m':float(np.median([v['left_m'] for v in matches])),'recovery_terminal_median_right_m':float(np.median([v['right_m'] for v in matches]))})
out=ROOT/'report/assets/handover_progress_review/misalignment_analysis.json';out.write_text(json.dumps({'note':'Recovery endpoints are demonstration endpoints, not verified runtime exits. Nearest determined by 14-joint RMSE independently per normal frame. FK end-frame origins, not bottle TCP. Label P2 starts are draft.','records':records},indent=2)+'\n')
for v in records:
 print('ep',v['episode'],'f',v['frame'],'p2',v['p2_label_start'],'P2diff LR',round(v['distance_to_nominal_p2_left_m'],3),round(v['distance_to_nominal_p2_right_m'],3),'nearest',v['nearest_recovery_terminal'],'med LR',round(v['recovery_terminal_median_left_m'],3),round(v['recovery_terminal_median_right_m'],3),'hands',round(v['normal_state'][7],2),round(v['normal_state'][15],2))
