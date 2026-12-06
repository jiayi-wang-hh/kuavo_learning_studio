"""Deterministic transition guards; no ROS/model imports or success fabrication."""
import math


def validate(config):
    if type(config.get('enabled',False)) is not bool:raise ValueError('Invalid transition_safety.enabled')
    if not config.get('enabled'):return
    for key in ('scene_timeout','multi_open_stable_seconds','cancel_no_target_after_seconds','no_grasp_timeout_seconds'):
        v=config.get(key)
        if type(v) not in (int,float) or not math.isfinite(v) or v<=0:raise ValueError('Invalid transition_safety.'+key)
    if config['cancel_no_target_after_seconds']>=config['no_grasp_timeout_seconds']:raise ValueError('No-target grace must precede no-grasp timeout')


class MultiOpenGate:
    """Only source frames after a continuously open feedback/command window may vote."""
    def __init__(self,seconds,threshold=.15,max_gap=.5):
        self.seconds,self.threshold,self.max_gap=seconds,threshold,max_gap
        self.since=self.previous=None
    def observe(self,stamp,state,command,feedback_history=None):
        previous=self.previous
        if not math.isfinite(stamp):self.since=self.previous=None;return
        if previous is not None and stamp<previous:self.since=None
        opened=all(math.isfinite(float(state[i])) and abs(state[i])<=self.threshold for i in (7,15))
        if command is not None:opened=opened and all(math.isfinite(float(command[i])) and command[i]<=self.threshold for i in (7,15))
        if not opened:
            self.since=None;self.previous=stamp;return
        if feedback_history is None:
            # Legacy/direct callers without sensor history cannot establish continuity across a gap.
            if previous is not None and stamp-previous>self.max_gap:self.since=None
        else:
            history=list(feedback_history)
            if not history or abs(float(history[-1][0])-stamp)>1e-6:
                self.since=None;self.previous=stamp;return
            start=len(history)-1
            for i in range(len(history)-1,-1,-1):
                t,hands=history[i]
                if not math.isfinite(t) or len(hands)!=2 or any(not math.isfinite(float(v)) or abs(v)>self.threshold for v in hands):break
                if i<len(history)-1 and not 0<=history[i+1][0]-t<=self.max_gap:break
                start=i
            block_start=float(history[start][0])
            # A real close/gap in the cached stream resets the epoch. A slow policy call alone does not.
            if previous is not None and (start>0 or history[0][0]>previous+self.max_gap):
                self.since=max(self.since if self.since is not None else stamp,block_start)
        self.since=stamp if self.since is None else self.since
        self.previous=stamp

    def status(self,snapshot=None):
        boundary=None if self.since is None else self.since+self.seconds
        return dict(open_since=self.since,last_feedback_stamp=self.previous,not_before_ros=boundary,
                    open_seconds=0. if self.since is None or self.previous is None else self.previous-self.since,
                    post_open_vote_count=len(self.filter(snapshot).get('recent_votes',[])) if snapshot else 0)
    def filter(self,snapshot):
        empty=dict(snapshot,last=None,fresh=False,streak=0,recent_votes=[])
        if self.since is None or self.previous is None or self.previous-self.since<self.seconds:return empty
        cutoff=self.since+self.seconds
        recent=[r for r in snapshot.get('recent_votes',[]) if r.get('stamp_s',-math.inf)>cutoff]
        if not snapshot.get('last') or snapshot['last'].get('stamp_s',-math.inf)<=cutoff:return empty
        return dict(snapshot,recent_votes=recent)


def scene_after_boundary(snapshot,boundary,normal_hits,recovery_hits):
    from .skill_demo import stable_monitor_vote
    last=snapshot.get('last') or {}
    if last.get('stamp_s',-math.inf)<=boundary:return None
    return last.get('skill') if stable_monitor_vote(snapshot,normal_hits,recovery_hits) else None


def no_grasp_decision(cycle,elapsed,state,command,snapshot,config,normal_hits,recovery_hits):
    """Never bypass a completed grasp/release success gate; return cancel/reselect/stop advice."""
    if cycle.stage!='waiting_for_grasp' or cycle.completed_cycles:return None
    if elapsed>=config['no_grasp_timeout_seconds']:return 'stop'
    if elapsed<config['cancel_no_target_after_seconds']:return None
    if command is None or any(abs(state[i])>.15 or command[i]>.15 for i in (7,15)):return None
    from .skill_demo import stable_monitor_vote
    if stable_monitor_vote(snapshot,normal_hits,recovery_hits):return (snapshot.get('last') or {}).get('skill')
    return None
