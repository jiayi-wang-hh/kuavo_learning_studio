"""Offline late pregrasp candidate from all 19 episodes; no deployment change."""
import json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw,ImageFont
import av
from kuavo_deploy.utils.handover_entry import late_window
from kuavo_deploy.utils.precontact_entry import fk_positions
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
DATA=Path('/media/data/training_data/task4-a_bottle_handover_failure/backup/lerobot')
p=DATA/'data/chunk-000/file-000.parquet';rows=pq.read_table(p).to_pylist()
urdf=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']
def q(r):return np.array(r['observation.state'][:7]+r['observation.state'][8:15])
phases=[(.30,.50),(.70,.85),(.80,.90),(.85,.95)]
results=[]
for phase in phases:
 gs={};bounds={}
 for ep in range(19):
  gs[ep],bounds[ep]=late_window([r for r in rows if r['episode_index']==ep],phase)
 medians=np.array([np.median([q(r) for r in gs[ep]],axis=0) for ep in range(19)])
 median=np.median(medians,axis=0);samples=[r for rr in gs.values() for r in rr]
 rep=min(samples,key=lambda r:np.linalg.norm(q(r)-median))
 target=q(rep);xyz=np.array([fk_positions(urdf,z)[1] for z in medians]);tx=np.array(fk_positions(urdf,target));dist=np.linalg.norm(xyz-tx[1],axis=1)
 results.append(dict(schema=1,skill='fallen',unit='radians',dataset=str(DATA),phase_range=list(phase),
  stage='late_first_pregrasp_before_first_command_closure',episode_count=19,sample_count=len(samples),
  method='Right-arm cumulative joint-arc phase before first right command/feedback >0.15; coordinatewise median of 19 equally weighted episode medians; nearest actual 14-joint sample in same phase range.',
  median=median.tolist(),target=target.tolist(),representative=dict(episode=int(rep['episode_index']),frame=int(rep['frame_index']),timestamp=float(rep['timestamp']),approach_phase=rep['approach_phase']),
  first_closure_frame=bounds[rep['episode_index']]['closing_frame'],seconds_before_closure=(bounds[rep['episode_index']]['closing_frame']-rep['frame_index'])/10.,
  gripper_feedback=[rep['observation.state'][7],rep['observation.state'][15]],gripper_command=[rep['action'][7],rep['action'][15]],
  median_to_target_l2_rad=float(np.linalg.norm(target-median)),median_to_target_max_joint_rad=float(np.max(abs(target-median))),
  target_left_xyz_m=tx[0].tolist(),target_right_xyz_m=tx[1].tolist(),
  episode_pose_distance_to_median_quantiles_rad=np.quantile(np.linalg.norm(medians-median,axis=1),[0,.25,.5,.75,.9,1]).tolist(),
  episode_ee_distance_to_coordinate_median_quantiles_m=np.quantile(np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1),[0,.25,.5,.75,.9,1]).tolist(),
  episode_right_ee_distance_to_target_quantiles_m=np.quantile(dist,[0,.25,.5,.75,.9,1]).tolist(),
  episode_summaries=[dict(episode=ep,frames=[int(r['frame_index']) for r in gs[ep]],right_xyz_m=xyz[ep].tolist(),distance_to_target_m=float(dist[ep]),**bounds[ep]) for ep in range(19)],
  source=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()),
  review_status='offline_candidate_only_not_deployed',limitations='Late approach is a joint-motion proxy, not physical bottle distance or guaranteed no contact. All19 retained; spread remains, no claim of narrow common posture. No collision/path validation or policy/robot test.'))
(OUT/'phase_comparison.json').write_text(json.dumps(results,indent=2))
late=results[-1];(OUT/'late_pregrasp_median_candidate.json').write_text(json.dumps(late,indent=2))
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
ep=late['representative']['episode'];fi=late['representative']['frame']
image(ep,fi,'head_cam_h').save(OUT/'late_pregrasp_head.png')
canvas=Image.new('RGB',(1272,270),'white');draw=ImageDraw.Draw(canvas)
for col,cam in enumerate(['head_cam_h','wrist_cam_l','wrist_cam_r']):
 canvas.paste(image(ep,fi,cam).resize((424,240)),(col*424,0));draw.text((col*424+4,244),f'ep{ep} frame{fi}: {cam}',font=font,fill='black')
canvas.save(OUT/'late_pregrasp_three_cameras.jpg')
canvas=Image.new('RGB',(1272,810),'white');draw=ImageDraw.Draw(canvas)
# Context: candidate, later open frame, first closure frame. No assumption that open means no contact.
for row,idx in enumerate([fi,min(fi+2,late['first_closure_frame']-1),late['first_closure_frame']]):
 for col,cam in enumerate(['head_cam_h','wrist_cam_l','wrist_cam_r']):
  canvas.paste(image(ep,idx,cam).resize((424,240)),(col*424,row*270));draw.text((col*424+4,row*270+244),f'ep{ep} frame{idx}: {cam}',font=font,fill='black')
canvas.save(OUT/'late_pregrasp_context.jpg')
for x in results:
 print(x['phase_range'],x['representative'],'Rxyz',x['target_right_xyz_m'],'radial p50/90/max',np.array(x['episode_ee_distance_to_coordinate_median_quantiles_m'])[[2,4,5]].round(3).tolist())
print('selected',json.dumps({k:late[k] for k in ['representative','first_closure_frame','seconds_before_closure','gripper_feedback','gripper_command','median_to_target_l2_rad','median_to_target_max_joint_rad','target_right_xyz_m','episode_right_ee_distance_to_target_quantiles_m']},indent=2))
# Final choice: retain all19 and account for joint posture AND FK position centrality.
# Scales are empirical median radii, not collision/reach thresholds.
qmed=np.array(late['median']);epq=np.array([np.median([q(r) for r in gs[ep]],axis=0) for ep in range(19)])
epxyz=np.array([fk_positions(urdf,z)[1] for z in epq]);pmed=np.median(epxyz,axis=0)
qscale=float(np.median(np.linalg.norm(epq-qmed,axis=1)));pscale=float(np.median(np.linalg.norm(epxyz-pmed,axis=1)))
def score(r):
 z=q(r);pos=np.array(fk_positions(urdf,z)[1])
 return float((np.linalg.norm(z-qmed)/qscale)**2+(np.linalg.norm(pos-pmed)/pscale)**2)
rep=min([r for rr in gs.values() for r in rr],key=score);target=q(rep);xyz=np.array(fk_positions(urdf,target));ep=rep['episode_index'];fi=rep['frame_index']
final=dict(late,target=target.tolist(),representative=dict(episode=ep,frame=fi,timestamp=float(rep['timestamp']),approach_phase=rep['approach_phase']),
 first_closure_frame=bounds[ep]['closing_frame'],seconds_before_closure=(bounds[ep]['closing_frame']-fi)/10.,
 gripper_feedback=[rep['observation.state'][7],rep['observation.state'][15]],gripper_command=[rep['action'][7],rep['action'][15]],
 target_left_xyz_m=xyz[0].tolist(),target_right_xyz_m=xyz[1].tolist(),
 median_to_target_l2_rad=float(np.linalg.norm(target-qmed)),median_to_target_max_joint_rad=float(np.max(abs(target-qmed))),
 right_ee_coordinate_median_m=pmed.tolist(),right_ee_target_distance_to_coordinate_median_m=float(np.linalg.norm(xyz[1]-pmed)),
 episode_right_ee_distance_to_target_quantiles_m=np.quantile(np.linalg.norm(epxyz-xyz[1],axis=1),[0,.25,.5,.75,.9,1]).tolist(),
 selection='Minimum sum of squared (14-joint distance to joint-coordinate median / episode median joint radius) and (right FK position distance to Cartesian-coordinate median / episode median position radius), within all19 late85-95% open-hand samples. Not filename or first-bag selection.',
 selection_score=score(rep),joint_scale_rad=qscale,position_scale_m=pscale,
 review=dict(kind='head plus both wrists and before-first-closure context; measured hands and commands open; no model/robot execution',target_sha256=hashlib.sha256(json.dumps(target.tolist(),separators=(',',':')).encode()).hexdigest()))
(OUT/'near_bottle_center_candidate.json').write_text(json.dumps(final,indent=2))
image(ep,fi,'head_cam_h').save(OUT/'near_bottle_center_head.png')
canvas=Image.new('RGB',(1272,270),'white');draw=ImageDraw.Draw(canvas)
for col,cam in enumerate(['head_cam_h','wrist_cam_l','wrist_cam_r']):
 canvas.paste(image(ep,fi,cam).resize((424,240)),(col*424,0));draw.text((col*424+4,244),f'ep{ep} frame{fi}: {cam}',font=font,fill='black')
canvas.save(OUT/'near_bottle_center_three_cameras.jpg')
print('FINAL joint+FK candidate',final['representative'],'rightxyz',final['target_right_xyz_m'],'FK median distance',final['right_ee_target_distance_to_coordinate_median_m'],'before closure',final['seconds_before_closure'])
