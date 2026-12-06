"""Bounded first-policy joint handoff; the existing SafetySupervisor still checks sends."""
import math
import numpy as np

ARMS=np.r_[0:7,8:15]


def validate(config):
    if type(config.get('enabled')) is not bool:raise ValueError('Invalid recovery_policy_handoff.enabled')
    if not config['enabled']:return
    for key in ('max_joint_step','timeout'):
        if type(config.get(key)) not in (int,float) or not math.isfinite(config[key]) or config[key]<=0:
            raise ValueError('Invalid recovery_policy_handoff.'+key)
    if config['max_joint_step']>.025:raise ValueError('Handoff joint step must not exceed .025 rad')
    if type(config.get('ramp_steps')) is not int or config['ramp_steps']<1:
        raise ValueError('Invalid handoff ramp_steps')


class PolicyHandoff:
    def __init__(self, state, config, now, previous_command=None):
        validate(config)
        self.previous=self.vector(state); self.config=config; self.created=float(now);self.started=None
        self.command_source='measured_after_entry'
        if previous_command is not None:
            command=np.asarray(previous_command,float)
            if command.shape!=(14,) or not np.isfinite(command).all():raise ValueError('Invalid last sent handoff command')
            self.previous[ARMS]=command
            self.command_source='last_safety_sent_arm_command'
        if not math.isfinite(self.created):raise ValueError('Invalid handoff creation time')
        self.steps=0; self.done=False

    @staticmethod
    def vector(value):
        value=np.asarray(value,float)
        if value.shape!=(16,) or not np.isfinite(value).all():raise ValueError('Invalid handoff action/state')
        return value.copy()

    def apply(self, raw, now):
        raw=self.vector(raw)
        if self.done:return raw,dict(stage='policy',steps=self.steps)
        now=float(now)
        if not math.isfinite(now) or now<self.created:raise ValueError('Invalid handoff clock')
        if self.started is None:self.started=now  # Initial model latency is covered by existing RPC/monitor guards.
        elapsed=now-self.started
        if not math.isfinite(elapsed) or elapsed<0 or elapsed>self.config['timeout']:
            raise TimeoutError('Recovery policy handoff did not converge; no action sent')
        self.steps+=1
        delta=raw[ARMS]-self.previous[ARMS]; error=float(abs(delta).max())
        limit=self.config['max_joint_step']*min(1.,(self.steps-1)/self.config['ramp_steps'])
        action=self.previous.copy()
        # First step holds the last accepted arm command (measured fallback). Subsequent joint commands
        # approach the policy target; no replay or gripper close while bridging.
        if self.steps>1:
            action[ARMS]+=np.clip(delta,-limit,limit)
            if error<=limit:
                action=raw; self.done=True
        self.previous=action.copy()
        return action,dict(stage='accepted_policy' if self.done else 'bridging',steps=self.steps,
                           elapsed=elapsed,max_raw_joint_delta=error,max_sent_joint_step=limit,
                           grippers_held=not self.done)
