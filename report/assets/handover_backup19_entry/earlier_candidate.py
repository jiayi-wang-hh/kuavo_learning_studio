"""Earlier, less dispersed backup19 pregrasp candidate; offline only."""
import json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw,ImageFont
import av
from kuavo_deploy.utils.handover_entry import late_window
from kuavo_deploy.utils.precontact_entry import fk_positions
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
old=json.loads((OUT/'near_bottle_center_candidate.json').read_text());source=Path(old['source']['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==old['source']['sha256']
DATA=source.parents[2];rows=pq.read_table(source).to_pylist();urdf=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']
def q(r):return np.array(r['observation.state'][:7]+r['observation.state'][8:15])
results=[]
for phase in [(.30,.50),(.40,.60),(.45,.65),(.50,.70),(.55,.75),(.60,.80),(.85,.95)]:
 gs={};bounds={}
 for ep in range(19):gs[ep],bounds[ep]=late_window([r for r in rows if r['episode_index']==ep],phase)
 epq=np.array([np.median([q(r) for r in gs[ep]],axis=0) for ep in range(19)])
 qm=np.median(epq,axis=0);ps=np.array([fk_positions(urdf,z)[1] for z in epq]);pm=np.median(ps,axis=0)
 qr=np.linalg.norm(epq-qm,axis=1);pr=np.linalg.norm(ps-pm,axis=1);qs=float(np.median(qr));s=float(np.median(pr))
 def score(r):return float((np.linalg.norm(q(r)-qm)/qs)**2+(np.linalg.norm(fk_positions(urdf,q(r))[1]-pm)/s)**2)
 samples=[r for rr in gs.values() for r in rr];rep=min(samples,key=score);target=q(rep);xyz=np.array(fk_positions(urdf,target));ep=rep['episode_index'];fi=rep['frame_index'];dist=np.linalg.norm(ps-xyz[1],axis=1)
 result=dict(old,phase_range=list(phase),stage='first_pregrasp_approach_before_command_closure',sample_count=len(samples),
  target=target.tolist(),median=qm.tolist(),representative=dict(episode=ep,frame=fi,timestamp=float(rep['timestamp']),approach_phase=rep['approach_phase']),
  first_closure_frame=bounds[ep]['closing_frame'],seconds_before_closure=(bounds[ep]['closing_frame']-fi)/10.,
  gripper_feedback=[rep['observation.state'][7],rep['observation.state'][15]],gripper_command=[rep['action'][7],rep['action'][15]],
  target_left_xyz_m=xyz[0].tolist(),target_right_xyz_m=xyz[1].tolist(),
  median_to_target_l2_rad=float(np.linalg.norm(target-qm)),median_to_target_max_joint_rad=float(np.max(abs(target-qm))),
  right_ee_coordinate_median_m=pm.tolist(),right_ee_target_distance_to_coordinate_median_m=float(np.linalg.norm(xyz[1]-pm)),
  episode_pose_distance_to_median_quantiles_rad=np.quantile(qr,[0,.25,.5,.75,.9,1]).tolist(),
  episode_ee_distance_to_coordinate_median_quantiles_m=np.quantile(pr,[0,.25,.5,.75,.9,1]).tolist(),
  episode_right_ee_distance_to_target_quantiles_m=np.quantile(dist,[0,.25,.5,.75,.9,1]).tolist(),
  episode_summaries=[dict(episode=e,frames=[r['frame_index'] for r in gs[e]],right_xyz_m=ps[e].tolist(),distance_to_target_m=float(dist[e]),**bounds[e]) for e in range(19)],
  selection='All19 equally weighted; same joint+FK median-radius normalized score as previous late candidate, within stated phase_range. Choose earlier55-75% as compromise retaining forward approach with lower median and90th-percentile position spread than85-95%.',
  selection_score=score(rep),joint_scale_rad=qs,position_scale_m=s,
  review=dict(kind='offline candidate; exact measured state and commanded/measured hands verified; image audit files generated; no robot/model execution',target_sha256=hashlib.sha256(json.dumps(target.tolist(),separators=(',',':')).encode()).hexdigest()),
  limitations='Approach phase is cumulative joint arc, not measured bottle distance. All19 retained. Distribution is narrower than previous late candidate but still not a universal aligned grasp pose. No collision/path or policy validation.')
 results.append(result)
(OUT/'earlier_phase_comparison.json').write_text(json.dumps(results,indent=2))
new=next(r for r in results if r['phase_range']==[.55,.75]);(OUT/'earlier_center_candidate.json').write_text(json.dumps(new,indent=2))
cols=['episode_index']
for cam in ['head_cam_h','wrist_cam_l','wrist_cam_r']:
 cols.extend(f'videos/observation.images.{cam}/{k}' for k in ['chunk_index','file_index','from_timestamp'])
meta={r['episode_index']:r for p in DATA.glob('meta/episodes/**/*.parquet') for r in pq.read_table(p,columns=cols).to_pylist()}
def image(ep,fi,cam):
 m=meta[ep];key=f'videos/observation.images.{cam}/';target=m[key+'from_timestamp']+fi/10.
 p=DATA/f'videos/observation.images.{cam}'/f"chunk-{m[key+'chunk_index']:03d}"/f"file-{m[key+'file_index']:03d}.mp4"
 with av.open(str(p)) as c:
  stream=c.streams.video[0];stream.thread_type='AUTO';c.seek(int(target/float(stream.time_base)),stream=stream,backward=True);best=None;err=float('inf')
  for f in c.decode(stream):
   t=float(f.pts*stream.time_base)
   if abs(t-target)<err:err=abs(t-target);best=f.to_image()
   if t>=target:break
  assert err<.051
  return best
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
ep=new['representative']['episode'];fi=new['representative']['frame']
image(ep,fi,'head_cam_h').save(OUT/'earlier_center_head.png')
canvas=Image.new('RGB',(1272,540),'white');draw=ImageDraw.Draw(canvas)
for row,(label,d) in enumerate([('Earlier',new),('Previous',old)]):
 ep=d['representative']['episode'];fi=d['representative']['frame']
 for col,cam in enumerate(['head_cam_h','wrist_cam_l','wrist_cam_r']):
  canvas.paste(image(ep,fi,cam).resize((424,240)),(424*col,270*row));draw.text((424*col+4,270*row+244),f'{label} ep{ep} f{fi}: {cam}',font=font,fill='black')
canvas.save(OUT/'earlier_vs_previous.jpg')
for r in results:print(r['phase_range'],r['representative'],'target radius50/90cm',np.round(np.array(r['episode_right_ee_distance_to_target_quantiles_m'])[[2,4]]*100,2).tolist())
print('CHOSEN',json.dumps({k:new[k] for k in ['representative','first_closure_frame','seconds_before_closure','target_right_xyz_m','gripper_feedback','gripper_command','sample_count']},indent=2))
