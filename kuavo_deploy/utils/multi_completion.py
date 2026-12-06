"""Measured left-arm withdrawal gate, independent of Progress Monitor."""
from collections import deque
import math


class MultiCompletion:
    def __init__(self,config,references):
        self.c=config
        self.references=references
        self.samples=deque()
        self.ready=False
        self.evidence={}

    def update(self,stamp,state,released):
        if not released:
            self.samples.clear();self.ready=False
            return False
        if self.samples and stamp<=self.samples[-1][0]:
            if stamp<self.samples[-1][0]:self.samples.clear();self.ready=False
            return self.ready
        q=state[:7]
        if not math.isfinite(stamp) or not all(math.isfinite(x) for x in q):
            raise ValueError('Invalid multi completion feedback')
        distances=[max(abs(a-b) for a,b in zip(q,r['q'])) for r in self.references]
        best=min(range(len(distances)),key=distances.__getitem__)
        self.evidence=dict(reference=self.references[best],pose_error=distances[best],duration=0.,
                           joint_range=None,speed=None,ready=False,measured=q[:])
        if (state[7]>self.c['open_threshold'] or distances[best]>self.c['pose_tolerance']
                or self.samples and stamp-self.samples[-1][0]>self.c['max_sample_gap']):
            self.samples.clear()
        if state[7]>self.c['open_threshold'] or distances[best]>self.c['pose_tolerance']:
            self.ready=False;return False
        self.samples.append((stamp,q[:],best))
        while len(self.samples)>1 and stamp-self.samples[1][0]>=self.c['stable_seconds']:
            self.samples.popleft()
        duration=stamp-self.samples[0][0]
        delta=max(max(s[1][i] for s in self.samples)-min(s[1][i] for s in self.samples) for i in range(7))
        speed=max(abs(q[i]-self.samples[0][1][i])/duration for i in range(7)) if duration>0 else None
        same=all(s[2]==best for s in self.samples)
        self.ready=(duration>=self.c['stable_seconds'] and delta<=self.c['stationary_delta']
                    and speed is not None and speed<=self.c['max_speed'] and same)
        self.evidence=dict(reference=self.references[best],pose_error=distances[best],duration=duration,
                           joint_range=delta,speed=speed,ready=self.ready)
        return self.ready


def load_completion(config,root):
    import json
    from pathlib import Path
    if not config.get('enabled',False):return None
    path=Path(config['reference_path'])
    if not path.is_absolute():path=Path(root)/path
    refs=json.loads(path.read_text())['references']
    for key in ('pose_tolerance','stable_seconds','stationary_delta','max_speed','max_sample_gap','open_threshold'):
        if type(config.get(key)) not in (int,float) or not math.isfinite(config[key]) or config[key]<=0:
            raise ValueError('Invalid multi_completion.'+key)
    grace=config.get('autonomous_withdrawal_seconds',5.)
    if type(grace) not in (int,float) or not math.isfinite(grace) or grace<=0:
        raise ValueError('Invalid autonomous_withdrawal_seconds')
    if not refs or any(len(r['q'])!=7 or not all(math.isfinite(q) for q in r['q']) for r in refs):
        raise ValueError('Invalid multi completion references')
    return MultiCompletion(config,refs)


class WithdrawalDeadline:
    """Allow a bounded model withdrawal after verified release and normal scene."""
    def __init__(self,seconds):
        self.seconds=seconds
        self.since=None

    def due(self,now,released,fresh,normal):
        # Once confirmed, classifier flicker cannot restart the withdrawal clock.
        if not released:
            self.since=None
            return False
        if fresh and normal and self.since is None:self.since=now
        return bool(fresh and self.since is not None and now-self.since>=self.seconds)


def normal_two_of_three(snapshot):
    """Count distinct recent source frames, never reuse a frame as multiple votes."""
    if not snapshot.get('fresh'):return False
    rows=snapshot.get('recent_votes',[])[-3:]
    stamps=[r.get('stamp_s') for r in rows]
    return (len(rows)==3 and all(isinstance(t,(int,float)) and math.isfinite(t) for t in stamps)
            and len(set(stamps))==3 and sum(r.get('skill')=='normal' for r in rows)>=2)
