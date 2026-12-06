"""Observation-bound A2 proxy: left close/release plus accepted post-pick progress."""
from collections import deque
from .skill_demo import RecoveryGripperCycle


class A2ProgressGate:
    def __init__(self,spec):
        self.spec=spec
        self.traces=deque()
        self.enabled=False
        self.pending=False
        self.phase_seen=False
        self.cycle=0
        self.revision=0
        self.start_stamp=float('-inf')
        self.last_process=None
        self.hand=RecoveryGripperCycle(spec)

    def _reset(self,stamp):
        self.enabled=self.pending=self.phase_seen=False
        self.start_stamp=stamp
        self.hand=RecoveryGripperCycle(self.spec)
        self.cycle+=1
        self.revision+=1
        baseline=[r for r in self.traces if r[0]<stamp]
        if baseline:
            _,cmd,fb=baseline[-1]
            self.hand.open_seen=fb<=self.spec['release_threshold'] and (cmd is None or cmd<=self.spec['release_threshold'])
        for t,cmd,fb in self.traces:
            if t>=stamp:
                self.hand.update(cmd,fb,t)

    def _refresh(self):
        if (self.phase_seen or not self.spec.get('require_progress', True)) and self.hand.stage=='released' and self.hand.completed_cycles>=1:
            if not self.enabled:
                self.enabled=self.pending=True
                self.revision+=1

    def progress(self,prediction):
        phase,stamp=prediction['process'],prediction['stamp']
        if phase=='P1' and self.last_process not in (None,'P1') and stamp>=self.start_stamp:
            self._reset(stamp)
        self.last_process=phase
        if stamp>=self.start_stamp and phase in ('P2','P2a','P2b','P3','P4'):
            self.phase_seen=True
        self._refresh()

    def observe(self,stamp,feedback,command):
        if self.traces and stamp<=self.traces[-1][0]:
            if stamp<self.traces[-1][0]:
                self.traces.clear();self._reset(stamp)
            return
        self.traces.append((stamp,command,feedback))
        while self.traces and stamp-self.traces[0][0]>90.:
            self.traces.popleft()
        # Close the gate promptly when the left arm starts a NEW grasp after A2,
        # even if the next chunk's P1 prediction has not arrived yet.
        if (self.enabled and command is not None and command>=self.spec['grasp_command_threshold']
                and feedback>=self.spec['grasp_feedback_threshold']):
            self._reset(stamp)
        else:
            self.hand.update(command,feedback,stamp)
        self._refresh()
