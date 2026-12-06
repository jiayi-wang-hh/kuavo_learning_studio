"""Offline backup-19 entry audit; no deployment/model/ROS writes."""
import json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from kuavo_deploy.utils.precontact_entry import fk_positions
from kuavo_deploy.utils.handover_entry import late_window
from kuavo_deploy.utils.approach_entry import window_from_bounds
from PIL import Image,ImageDraw,ImageFont
import av

ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
DATA=Path('/media/data/training_data/task4-a_bottle_handover_failure/backup/lerobot')
source=DATA/'data/chunk-000/file-000.parquet';rows=pq.read_table(source).to_pylist()
urdf=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']
groups={};audit=[];prefixes={};approaches={}
for ep in sorted({int(r['episode_index']) for r in rows}):
 rr=sorted([r for r in rows if r['episode_index']==ep],key=lambda r:r['frame_index']);groups[ep]=rr
 v=np.array([r['observation.state'] for r in rr]);a=np.array([r['action'] for r in rr]);q=np.c_[v[:,:7],v[:,8:15]]
 assert np.isfinite(v).all() and np.isfinite(a).all()
 # Common initial stage only: maximum first one second, contiguous from first frame,
 # both commands and measured hands open; stop before any joint leaves 0.03 rad of first pose.
 stop=0
 for i in range(min(10,len(rr))):
  if max(abs(v[i,7]),abs(v[i,15]),abs(a[i,7]),abs(a[i,15]))>.15 or np.max(abs(q[i]-q[0]))>.03:break
  stop=i+1
 assert stop>0
 prefixes[ep]=rr[:stop]
 _,bounds=late_window(rr)
 approaches[ep]=window_from_bounds(rr,'right',bounds['start_frame'],bounds['preclose_frame'],(.30,.50))
 audit.append(dict(episode=ep,frames=len(rr),prefix_frames=[0,stop-1],prefix_count=stop,**bounds,
   middle_approach_frames=[int(r['frame_index']) for r in approaches[ep]]))

def q(row):return np.array(row['observation.state'][:7]+row['observation.state'][8:15])

def center(gs,stage):
 ep_medians=np.array([np.median([q(r) for r in rr],axis=0) for rr in gs.values()])
 median=np.median(ep_medians,axis=0)
 samples=[r for rr in gs.values() for r in rr]
 distances=np.array([np.linalg.norm(q(r)-median) for r in samples]);row=samples[int(np.argmin(distances))];target=q(row)
 epdist=np.linalg.norm(ep_medians-median,axis=1)
 rxyz=np.array([fk_positions(urdf,x)[1] for x in ep_medians]);targetxyz=np.array(fk_positions(urdf,target))
 return dict(schema=1,skill='fallen',unit='radians',dataset=str(DATA),stage=stage,
  method='Coordinate-wise median across 19 per-episode medians, then nearest actual measured frame in the SAME stage; all14 joints unscaled Euclidean distance. Every episode has one vote.',
  episode_count=len(gs),sample_count=len(samples),median=median.tolist(),target=target.tolist(),
  representative=dict(episode=int(row['episode_index']),frame=int(row['frame_index']),timestamp=float(row['timestamp'])),
  gripper_feedback=[row['observation.state'][7],row['observation.state'][15]],gripper_command=[row['action'][7],row['action'][15]],
  median_to_target_l2_rad=float(np.min(distances)),median_to_target_max_joint_rad=float(np.max(abs(target-median))),
  episode_median_distance_quantiles_rad=np.quantile(epdist,[0,.25,.5,.75,1]).tolist(),
  right_ee_episode_position_quantiles_m=np.quantile(rxyz,[0,.25,.5,.75,1],axis=0).tolist(),
  target_left_xyz_m=targetxyz[0].tolist(),target_right_xyz_m=targetxyz[1].tolist(),
  source=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
  review_status='offline_candidate_only_not_deployed',
  limitations='A fixed measured posture, not a bottle-relative grasp target; joint median is not an IK or collision certificate. First-frame prefixes can be very short. No model inference or robot test.')

initial=center(prefixes,'initial_open_prefix');mid=center(approaches,'middle_pregrasp_approach')
for name,d in [('initial_median_candidate.json',initial),('middle_approach_candidate.json',mid)]:
 (OUT/name).write_text(json.dumps(d,indent=2))
(OUT/'episode_audit.json').write_text(json.dumps(audit,indent=2))
cols=['episode_index']
for cam in ['head_cam_h','wrist_cam_l','wrist_cam_r']:
 cols.extend(f'videos/observation.images.{cam}/{k}' for k in ['chunk_index','file_index','from_timestamp'])
meta={int(r['episode_index']):r for p in DATA.glob('meta/episodes/**/*.parquet') for r in pq.read_table(p,columns=cols).to_pylist()}

def image(ep,fi,cam):
 m=meta[ep];key=f'videos/observation.images.{cam}/'
 p=DATA/f'videos/observation.images.{cam}'/f"chunk-{m[key+'chunk_index']:03d}"/f"file-{m[key+'file_index']:03d}.mp4"
 target=m[key+'from_timestamp']+fi/10
 with av.open(str(p)) as c:
  stream=c.streams.video[0];stream.thread_type='AUTO';c.seek(int(target/float(stream.time_base)),stream=stream,backward=True)
  best=None;err=np.inf
  for f in c.decode(stream):
   t=float(f.pts*stream.time_base)
   if abs(t-target)<err:best=f.to_image();err=abs(t-target)
   if t>=target:break
  assert err<.051,(ep,fi,err)
  return best
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
for name,d in [('initial',initial),('approach',mid)]:
 ep=d['representative']['episode'];fi=d['representative']['frame']
 image(ep,fi,'head_cam_h').save(OUT/f'{name}_head.png')
 canvas=Image.new('RGB',(1272,270),'white');draw=ImageDraw.Draw(canvas)
 for i,cam in enumerate(['head_cam_h','wrist_cam_l','wrist_cam_r']):
  canvas.paste(image(ep,fi,cam).resize((424,240)),(i*424,0));draw.text((i*424+5,244),f'{name} ep{ep} frame{fi}: {cam}',font=font,fill='black')
 canvas.save(OUT/f'{name}_three_cameras.jpg')
# Source variation review, all episode first head frames (4 rows x 5 columns).
canvas=Image.new('RGB',(1696,1040),'white');draw=ImageDraw.Draw(canvas)
for ep in groups:
 x=(ep%4)*424;y=(ep//4)*208
 canvas.paste(image(ep,0,'head_cam_h').resize((339,192)),(x,y));draw.text((x+4,y+192),f'episode {ep}, frame 0',font=font,fill='black')
canvas.save(OUT/'all_initial_frames.jpg')
print('INITIAL',json.dumps(initial,indent=2));print('APPROACH',json.dumps(mid,indent=2))
