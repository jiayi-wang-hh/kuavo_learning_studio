"""Run-local per-arm history rollback. No fixed pose catalog, ROS or model imports.

Open/slow feedback plus process evidence is an idle-pose proxy, not proof of contact
clearance. Left/right stationary targets are selected independently; only direct endpoint interpolation is used.
"""
from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
from .recovery_entry import joints, move_right_arm

PROCESSES = {'P1', 'P2', 'P2a', 'P2b', 'P3', 'P4'}
ARM = {'left': (0, 7), 'right': (8, 15)}


class NoHistoryAnchor(RuntimeError):
    """No candidate found; distinct from any motion/feedback/control failure."""
    pass


def validate_config(c):
    if type(c.get('enabled')) is not bool:
        raise ValueError('task_anchor.enabled must be boolean')
    if not c['enabled']:
        return
    for k in ['history_seconds', 'max_progress_age', 'candidate_seconds', 'max_sample_gap',
              'candidate_speed', 'stationary_delta', 'motion_speed', 'pose_tolerance', 'max_transition_delta', 'resume_timeout']:
        if type(c.get(k)) not in (int, float) or not math.isfinite(c[k]) or c[k] <= 0:
            raise ValueError('Invalid task_anchor.' + k)
    if not 0 < c['confidence'] <= 1 or not 0 < c['open_threshold'] < 1:
        raise ValueError('Invalid anchor confidence/open threshold')
    if type(c['resume_hits']) is not int or c['resume_hits'] < 1:
        raise ValueError('resume_hits must be a positive integer')
    if c['candidate_seconds'] >= c['history_seconds']:
        raise ValueError('Candidate window exceeds history')
    tolerance = c.get('bag_initial_final_tolerance', c['motion']['arrival_tolerance'])
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Invalid task_anchor.bag_initial_final_tolerance')
    loss = c.get('motion_vlm_loss_timeout', 3.)
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss <= 0:
        raise ValueError('Invalid task_anchor.motion_vlm_loss_timeout')
    m = c['motion']
    for k in ['duration', 'rate_hz', 'max_velocity', 'max_acceleration', 'arrival_tolerance',
              'left_hold_tolerance', 'arrival_timeout', 'stable_seconds']:
        if type(m.get(k)) not in (int, float) or not math.isfinite(m[k]) or m[k] <= 0:
            raise ValueError('Invalid anchor motion.' + k)
    if not 10 <= m['rate_hz'] <= 100 or m['stable_seconds'] >= m['arrival_timeout']:
        raise ValueError('Invalid anchor motion rate/arrival window')
    history_rules(c)


def history_rules(config):
    rules = config.get('skills', {})
    if set(rules) not in ({'front', 'multi', 'right'}, {'fallen'}):
        raise ValueError('task_anchor.skills requires front/multi/right history rules')
    for skill, rule in rules.items():
        if rule.get('arm') != ('left' if skill in ('front', 'multi') else 'right'):
            raise ValueError('History rule arm mismatch')
        if not rule.get('resume_processes') or not set(rule['resume_processes']) <= {'P2a','P2b','P3','P4'}:
            raise ValueError('Invalid resume processes')
    return rules


class ProgressTail:
    """Read only NEW complete log records; matching observation UUID is mandatory downstream."""
    def __init__(self, path):
        self.path = Path(path)
        self.offset = self.path.stat().st_size if self.path.exists() else 0
        self.partial = b''
        self.identity = None

    def poll(self):
        if not self.path.exists():
            return []
        st = self.path.stat()
        identity = (st.st_dev, st.st_ino)
        if (self.identity is not None and identity != self.identity) or st.st_size < self.offset:
            raise RuntimeError('Progress log rotated/truncated during demo')
        self.identity = identity
        with self.path.open('rb') as f:
            f.seek(self.offset)
            data = f.read(1 << 20)
            self.offset = f.tell()
        lines = (self.partial + data).split(b'\n')
        self.partial = lines.pop()
        return [json.loads(line) for line in lines if line]


class ArmMemory:
    def __init__(self, config, emit):
        self.c, self.rules, self.emit = config, history_rules(config), emit
        self.samples = deque()
        self.actions = deque()
        self.predictions = deque()
        self.cycle = 0
        self.requests = {}
        self.latest = None
        self.consumed = set()
        self.epoch = 0

    def clear(self, reason):
        self.samples.clear()
        self.actions.clear()
        self.predictions.clear()
        self.requests.clear()
        self.latest = None
        self.consumed.clear()
        self.epoch += 1
        self.emit('anchor_memory_reset', reason=reason, epoch=self.epoch)

    def request(self, obs_id, stamp, state, wall):
        self.requests[obs_id] = (stamp, joints(state, 16), wall)
        self.requests = {k:v for k,v in self.requests.items() if wall-v[2] <= self.c['history_seconds']}

    def prediction(self, row, wall):
        obs_id = row.get('observation_id')
        if row.get('event') != 'prediction' or obs_id not in self.requests or obs_id in self.consumed:
            return None
        self.consumed.add(obs_id)
        stamp, state, sent = self.requests[obs_id]
        timing = row.get('timing', {})
        # No rebinding an old feature to the latest camera or latest joint state.
        age = wall - sent
        if (row.get('predicted_process') not in PROCESSES or
                not 0 <= age <= self.c['max_progress_age'] or
                timing.get('observation_id') != obs_id or
                not isinstance(row.get('frame_age_ms'), (int, float)) or
                not 0 <= row['frame_age_ms'] <= self.c['max_progress_age'] * 1000 or
                not math.isfinite(row.get('confidence', float('nan'))) or
                row['confidence'] < self.c['confidence']):
            return None
        if self.latest and stamp <= self.latest['stamp']:
            return None
        if row['predicted_process'] == 'P1' and self.latest and self.latest['process'] != 'P1':
            # Track process cycles without discarding independent stationary arm references.
            self.cycle += 1
            self.emit('anchor_cycle_boundary', cycle=self.cycle, observation_id=obs_id)
        self.latest = dict(stamp=stamp, process=row['predicted_process'], confidence=row['confidence'],
                           observation_id=obs_id, wall=sent, state=state)
        self.predictions.append(deepcopy(self.latest))
        while self.predictions and stamp-self.predictions[0]['stamp'] > self.c['history_seconds']:
            self.predictions.popleft()
        self.emit('anchor_progress', **self.latest, epoch=self.epoch)
        return self.latest

    def sample(self, stamp, state, wall):
        state = joints(state, 16)
        if self.samples and stamp <= self.samples[-1]['stamp']:
            if stamp < self.samples[-1]['stamp']:
                self.clear('feedback_clock_reversed')
            return
        process = self.latest
        if process and not 0 <= wall-process['wall'] <= self.c['max_progress_age']:
            process = None
        self.samples.append(dict(stamp=stamp, state=state, process=process, wall=wall))
        self.emit('anchor_sample', stamp=stamp, state=state,
                  process=process['process'] if process else None,
                  process_observation_id=process['observation_id'] if process else None, epoch=self.epoch)
        while self.samples and stamp-self.samples[0]['stamp'] > self.c['history_seconds']:
            self.samples.popleft()

    def executed(self, stamp, state, action, wall):
        # Called only AFTER env.step. Never stores a proposed/discarded future chunk.
        record = dict(stamp=float(stamp), state=joints(state,16), action=joints(action,16),
                      wall=float(wall), cycle=self.cycle, epoch=self.epoch)
        self.actions.append(record)
        while self.actions and stamp-self.actions[0]['stamp'] > self.c['history_seconds']:
            self.actions.popleft()
        self.emit('anchor_executed_action', **record)

    def process_at(self, sample):
        # Delayed prefix results can annotate their original timestamp, never the latest frame.
        for prediction in reversed(self.predictions):
            if prediction['stamp'] <= sample['stamp'] and 0 <= sample['wall']-prediction['wall'] <= self.c['max_progress_age']:
                return prediction
        return None

    @staticmethod
    def _window_speeds(samples,start):
        # Compare over >=50ms rather than amplifying 500Hz encoder noise.
        values=[]
        for i in range(1,len(samples)):
            j=i-1
            while j>=0 and samples[i]['stamp']-samples[j]['stamp']<.05:
                j-=1
            if j>=0:
                dt=samples[i]['stamp']-samples[j]['stamp']
                values.append((i,max(abs(a-b) for a,b in zip(samples[i]['state'][start:start+7],samples[j]['state'][start:start+7]))/dt))
        return values

    def select_arm(self,arm,now,cutoff=None):
        start,hand=ARM[arm]
        cutoff=now if cutoff is None else cutoff
        samples=[deepcopy(r) for r in self.samples if 0<=now-r['stamp']<=self.c['history_seconds'] and r['stamp']<=cutoff]
        if not samples:
            raise NoHistoryAnchor(f'No {arm} feedback history before trigger')
        # Latest real movement, not the artificial settling after STOPPING_NORMAL.
        motion=[i for i,speed in self._window_speeds(samples,start) if speed>self.c['motion_speed']]
        latest_motion=motion[-1] if motion else len(samples)
        for end in range(min(latest_motion-1,len(samples)-1),-1,-1):
            window=[samples[end]]
            for j in range(end-1,-1,-1):
                if window[-1]['stamp']-samples[j]['stamp']>self.c['max_sample_gap']:
                    break
                window.append(samples[j])
                if samples[end]['stamp']-samples[j]['stamp']>=self.c['candidate_seconds']:
                    break
            if window[0]['stamp']-window[-1]['stamp']<self.c['candidate_seconds']:
                continue
            if any(abs(r['state'][hand])>self.c['open_threshold'] for r in window):
                continue
            previous=[r for r in self.actions if r['stamp']<=window[-1]['stamp']]
            commands=previous[-1:]+[r for r in self.actions if window[-1]['stamp']<r['stamp']<=window[0]['stamp']]
            if any(abs(r['action'][hand])>self.c['open_threshold'] for r in commands):
                continue
            positions=[r['state'][start:start+7] for r in window]
            if max(max(q[i] for q in positions)-min(q[i] for q in positions) for i in range(7))>self.c['stationary_delta']:
                continue
            if any(speed>self.c['candidate_speed'] for _,speed in self._window_speeds(list(reversed(window)),start)):
                continue
            sample=window[0]
            return dict(arm=arm,stamp=sample['stamp'],state=sample['state'],q=sample['state'][start:start+7],
                        motion_seen=bool(motion),anchor=arm+'_last_stationary',epoch=self.epoch)
        raise NoHistoryAnchor(f'No open stationary {arm} anchor before its latest movement')

    def select(self,skill,now,cutoff=None):
        if skill not in self.rules:
            raise NoHistoryAnchor('Only front/multi/right use independent history rollback')
        selected={arm:self.select_arm(arm,now,cutoff) for arm in ARM}
        result=dict(skill=skill,arms=selected,resume_processes=self.rules[skill]['resume_processes'][:],
                    epoch=self.epoch,cycle=self.cycle,mode='independent_direct_interpolation')
        self.emit('anchor_pair_selected',**result)
        return result


def move_arm(arm, target, config, read_state, send, check, wait, clock, emit, lower, upper, hold_command=None):
    """Reuse existing bounded quintic trajectory; preserve the other measured arm, no finger commands."""
    start, hand = ARM[arm]
    stamp, state = read_state()
    q = state[:7] + state[8:15]
    target = joints(target, 7)
    offset = 0 if arm == 'left' else 7
    if any(not lo <= x <= hi for x,lo,hi in zip(target,lower[offset:offset+7],upper[offset:offset+7])):
        raise RuntimeError('Anchor target outside joint limits')
    if max(abs(x-y) for x,y in zip(target,q[offset:offset+7])) > config['max_transition_delta']:
        raise RuntimeError('Anchor transition exceeds maximum joint displacement')

    def read():
        t,s = read_state()
        if any(abs(s[i]) > config['open_threshold'] for i in (7,15)):
            raise RuntimeError('Anchor transition requires both grippers open; never opens a held parcel')
        a = s[:7]+s[8:15]
        if any(not lo <= x <= hi for x,lo,hi in zip(a,lower,upper)):
            raise RuntimeError('Measured arm outside limits')
        return t, a[7:]+a[:7] if arm == 'left' else a

    def transmit(a):
        send(a[7:]+a[:7] if arm == 'left' else a)

    move_right_arm({'right_target': target}, config['motion'], read, transmit, check, wait, clock,
                   lambda event, **fields: emit('anchor_motion', arm=arm, detail=event, **fields),
                   previous_command=(hold_command[7:]+hold_command[:7] if arm == 'left' else hold_command)
                   if hold_command is not None else None)


class AnchorTransition:
    def __init__(self, config, memory, move, read, emit, move_both=None):
        self.c,self.memory,self.move,self.read,self.emit = config,memory,move,read,emit
        self.move_both = move_both
        self.selected = None
        self.resume_state = None

    def assert_pose(self, expected):
        _,state = self.read()
        if any(abs(state[i]) > self.c['open_threshold'] for i in (7,15)):
            raise RuntimeError('Anchor requires open hands')
        error = max(abs(state[i]-expected[i]) for i in list(range(7))+list(range(8,15)))
        if error > self.c['pose_tolerance']:
            raise RuntimeError(f'Historical anchor not reached: {error:.4f} rad')

    def enter(self,skill,stamp,cutoff=None):
        selected=self.memory.select(skill,stamp,cutoff)
        _,current=self.read()
        if any(abs(current[i])>self.c['open_threshold'] for i in (7,15)):
            raise RuntimeError('Rollback requires open hands; refusing to release a held parcel')
        order=[self.memory.rules[skill]['arm']]
        order.append('right' if order[0]=='left' else 'left')
        # Validate BOTH targets before moving either arm.
        for side,(start,_) in ARM.items():
            if max(abs(a-b) for a,b in zip(current[start:start+7],selected['arms'][side]['q']))>self.c['max_transition_delta']:
                raise RuntimeError('Independent anchor exceeds direct interpolation displacement bound')
        self.emit('state',state='ANCHOR_ROLLBACK',active_skill=skill,arms=selected['arms'],mode='direct_interpolation')
        if self.move_both is not None:
            self.move_both(selected['arms']['left']['q']+selected['arms']['right']['q'])
        else:
            for side in order:
                start,_=ARM[side]
                _,measured=self.read()
                q=selected['arms'][side]['q']
                if max(abs(a-b) for a,b in zip(measured[start:start+7],q))>self.c['pose_tolerance']:
                    self.move(side,q)
                else:
                    self.emit('anchor_arm_already_stationary',arm=side,source_stamp=selected['arms'][side]['stamp'])
        _,reached=self.read()
        expected=reached[:]
        for side,(start,_) in ARM.items():
            expected[start:start+7]=selected['arms'][side]['q']
        self.assert_pose(expected)
        self.selected=deepcopy(selected)
        self.resume_state=reached[:]
        self.emit('state',state='RECOVERY_HISTORY_ENTRY_READY',active_skill=skill,
                  resume_state=self.resume_state,anchor_stamps={side:a['stamp'] for side,a in selected['arms'].items()})

    def leave(self,skill):
        if not self.selected or self.selected['skill']!=skill:
            raise RuntimeError('Recovery has no bound independent anchors')
        _,state=self.read()
        if any(abs(state[i])>self.c['open_threshold'] for i in (7,15)):
            raise RuntimeError('Recovery exit requires open hands')
        for side,(start,_) in ARM.items():
            if max(abs(a-b) for a,b in zip(state[start:start+7],self.resume_state[start:start+7]))>self.c['max_transition_delta']:
                raise RuntimeError('Normal anchor exceeds direct interpolation displacement bound')
        self.emit('state',state='NORMAL_ANCHOR_ALIGNMENT',finished_skill=skill,resume_state=self.resume_state,mode='direct_interpolation')
        if self.move_both is not None:
            self.move_both(self.resume_state[:7]+self.resume_state[8:15])
        else:
            for side,(start,_) in ARM.items():
                _,measured=self.read()
                q=self.resume_state[start:start+7]
                if max(abs(a-b) for a,b in zip(measured[start:start+7],q))>self.c['pose_tolerance']:
                    self.move(side,q)
        self.assert_pose(self.resume_state)
        self.memory.clear('recovery_exit')
        return self.selected['resume_processes'][:]
