"""Handover-specific measured regrasp and terminal-pose gates; no robot imports."""
import math
import json
from functools import lru_cache
from pathlib import Path


class RegraspCycle:
    def __init__(self,spec):
        self.s=spec;self.stage='waiting_for_grasp';self.completed_cycles=0;self.confirmed_grasps=0
        self.previous_time=None;self.grasp_since=self.release_since=None
        self.open_seen=False;self.holding_valid=False

    def update(self,command,feedback,now):
        if not math.isfinite(now) or self.previous_time is not None and now<self.previous_time:
            self.__init__(self.s);return self.stage
        valid=command is not None and all(math.isfinite(x) for x in (command,feedback))
        closed=valid and command>=self.s['grasp_command_threshold'] and feedback>=self.s['grasp_feedback_threshold']
        self.holding_valid=bool(closed)
        if self.previous_time==now:return self.stage
        if self.previous_time is not None and now-self.previous_time>self.s['max_observation_age']:
            self.grasp_since=self.release_since=None
        self.previous_time=now
        if not valid:
            self.grasp_since=self.release_since=None
            if command is None and math.isfinite(feedback) and feedback<=self.s['release_threshold']:self.open_seen=True
            return self.stage
        opened=command<=self.s['release_threshold'] and feedback<=self.s['release_threshold']
        if self.stage in ('waiting_for_grasp','released'):
            self.open_seen=self.open_seen or opened
            self.grasp_since=(now if self.grasp_since is None else self.grasp_since) if closed and self.open_seen else None
            if self.grasp_since is not None and now-self.grasp_since>=self.s['grasp_stable_seconds']:
                self.confirmed_grasps+=1;self.stage='grasp_observed';self.grasp_since=self.release_since=None
        else:
            self.release_since=(now if self.release_since is None else self.release_since) if opened else None
            if self.release_since is not None and now-self.release_since>=self.s['release_stable_seconds']:
                self.completed_cycles+=1;self.stage='released';self.release_since=self.grasp_since=None
        return self.stage


@lru_cache(maxsize=4)
def load_terminal(path):
    data=json.loads(Path(path).read_text())
    if data.get('schema')!=1 or not data.get('references'):raise ValueError('Invalid handover terminal reference')
    for row in data['references']:
        if len(row['right_q'])!=7 or len(row['right_xyz'])!=3 or not all(math.isfinite(x) for x in row['right_q']+row['right_xyz']):raise ValueError('Invalid terminal pose')
    return data


def terminal_evidence(state,config):
    if state is None:return {'ready':False,'reason':'missing_state'}
    from .precontact_entry import fk_positions
    from .skill_demo import root_path
    if len(state)!=16 or not all(math.isfinite(float(x)) for x in state):return {'ready':False,'reason':'invalid_state'}
    data=load_terminal(str(root_path(config['reference'])))
    q=list(map(float,state[:7]))+list(map(float,state[8:15]))
    xyz=fk_positions(data['urdf'],q)[1]
    rows=[]
    for r in data['references']:
        joint_error=max(abs(a-b) for a,b in zip(q[7:],r['right_q']))
        distance=sum((float(a)-b)**2 for a,b in zip(xyz,r['right_xyz']))**.5
        rows.append((max(joint_error/config['joint_tolerance'],distance/config['position_tolerance']),r,joint_error,distance))
    score,row,joint_error,distance=min(rows,key=lambda x:x[0])
    return dict(ready=score<=1.,nearest_episode=row['episode'],right_xyz=list(map(float,xyz)),
                max_joint_error_rad=joint_error,distance_m=distance,
                joint_tolerance=config['joint_tolerance'],position_tolerance=config['position_tolerance'])


def terminal_ready(state,config):
    return terminal_evidence(state,config)['ready']


def visual_ready(snapshot):
    rows=snapshot.get('recent_votes',[])[-3:]
    return bool(snapshot.get('fresh')
                and len({r.get('stamp_s') for r in rows if r.get('stamp_s') is not None
                         and r.get('handover_ready') is True}) >= 2)
