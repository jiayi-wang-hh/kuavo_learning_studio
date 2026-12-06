"""Pure configuration and vote logic for the automatic package demo (no ROS/SDK imports)."""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import threading

import yaml

ROOT = Path(__file__).resolve().parents[2]


def root_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_demo(path):
    spec = yaml.safe_load(root_path(path).read_text())
    from kuavo_deploy.utils.task_anchor import validate_config
    spec.setdefault('failure_policy', {'enabled': False, 'same_failure_retries': 1})
    experiment = spec.get('progress_experiment', {'enabled': False})
    if type(experiment.get('enabled')) is not bool:
        raise ValueError('Invalid progress_experiment.enabled')
    if experiment['enabled']:
        for key in ('head', 'weights'):
            if not root_path(experiment[key]).is_file():
                raise FileNotFoundError(experiment[key])
        if type(experiment.get('stable_frames')) is not int or experiment['stable_frames'] < 1:
            raise ValueError('Invalid progress stable_frames')
        for key in ('confidence', 'prediction_timeout_seconds'):
            if type(experiment.get(key)) not in (int, float) or not math.isfinite(experiment[key]) or experiment[key] <= 0:
                raise ValueError('Invalid progress ' + key)
        if experiment['confidence'] > 1 or len(experiment.get('weights_sha256', '')) != 64:
            raise ValueError('Invalid progress confidence or backbone hash')
    policy=spec['failure_policy']
    if type(policy.get('enabled')) is not bool:raise ValueError('Invalid failure_policy.enabled')
    if type(policy.get('same_failure_retries',1)) is not int or policy.get('same_failure_retries',1)<0:
        raise ValueError('Invalid failure_policy.same_failure_retries')
    spec.setdefault('multi_confirmation', {'enabled': False})
    mc=spec['multi_confirmation']
    if type(mc.get('enabled')) is not bool:raise ValueError('Invalid multi_confirmation.enabled')
    if mc['enabled']:
        if not spec.get('transition_safety',{}).get('enabled'):raise ValueError('Multi confirmation requires transition safety')
        if not root_path(mc['count_prompt']).is_file():raise FileNotFoundError(mc['count_prompt'])
    spec.setdefault('task_anchor', {'enabled': False})
    validate_config(spec['task_anchor'])
    from kuavo_deploy.utils.bag_initial_entry import validate_baseline
    validate_baseline(spec)
    if type(spec.get('multi_return_to_entry', False)) is not bool:
        raise ValueError('Invalid multi_return_to_entry')
    if spec.get('multi_return_to_entry', False) and not spec['task_anchor']['enabled']:
        raise ValueError('multi_return_to_entry requires task_anchor motion infrastructure enabled')
    if type(spec.get('multi_return_to_bag_last',False)) is not bool:
        raise ValueError('Invalid multi_return_to_bag_last')
    if spec.get('multi_return_to_bag_last',False):
        if spec.get('multi_return_to_entry',False):raise ValueError('Select only one multi exit target')
        if not spec['task_anchor']['enabled']:raise ValueError('Bag return requires shared motion infrastructure')
    if spec.get('multi_normal_handoff_reference'):
        if spec.get('multi_return_to_entry') or spec.get('multi_return_to_bag_last'):
            raise ValueError('Select only one multi exit target')
        if not spec['task_anchor']['enabled']:raise ValueError('Normal handoff requires shared motion infrastructure')
        from .normal_handoff import load_handoff
        load_handoff(root_path(spec['multi_normal_handoff_reference']))
    from .transition_safety import validate as validate_transition_safety
    validate_transition_safety(spec.get('transition_safety',{'enabled':False}))
    if spec.get('transition_safety',{}).get('enabled') and not spec['task_anchor']['enabled']:
        raise ValueError('transition_safety requires shared raw feedback/motion infrastructure')
    delay=spec.get('multi_exit_delay_seconds',3.)
    if type(delay) not in (int,float) or not math.isfinite(delay) or delay<=0:
        raise ValueError('Invalid multi_exit_delay_seconds')
    # Legacy setting is retained for old configs, but Normal phase gating is removed.
    spec['vlm_after_a2'] = {'enabled': False}
    release=spec.setdefault('pre_recovery_release',{'enabled':False})
    if type(release.get('enabled')) is not bool:raise ValueError('Invalid pre_recovery_release.enabled')
    if release['enabled']:
        for key in ('timeout','stable_seconds','open_threshold','arm_drift_tolerance'):
            value=release.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid pre_recovery_release.'+key)
        if release['stable_seconds']>=release['timeout']:raise ValueError('Invalid hand release timeout')
    from kuavo_deploy.utils.recovery_entry import validate_entry_config
    spec.setdefault('recovery_right_arm_entry', {'enabled': False})
    validate_entry_config(spec['recovery_right_arm_entry'])
    for name in ["recovery_hits", "normal_hits", "max_recoveries", "rpc_timeout_ms"]:
        if type(spec.get(name)) is not int or spec[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    spec.setdefault('monitor_recovery_timeout', 15.0)
    spec.setdefault('left_grasp_command_threshold', 0.5)
    spec.setdefault('left_grasp_feedback_threshold', 0.25)
    spec.setdefault('grasp_stable_seconds', 0.3)
    for common, legacy in [('grasp_command_threshold', 'left_grasp_command_threshold'),
                           ('grasp_feedback_threshold', 'left_grasp_feedback_threshold'),
                           ('release_threshold', 'left_release_threshold')]:
        spec.setdefault(common, spec[legacy])
        spec[legacy] = spec[common]
    for name in ["max_vote_gap_seconds", "max_vlm_result_age", "max_observation_age", "monitor_loss_timeout", "monitor_recovery_timeout",
                 "startup_timeout", "settle_timeout", "settle_window", "settle_max_joint_delta",
                 "settle_max_joint_velocity", "recovery_timeout", "verify_timeout", "minimum_recovery_seconds",
                 "demo_timeout", "left_release_threshold", "release_stable_seconds",
                 "left_grasp_command_threshold", "left_grasp_feedback_threshold", "grasp_stable_seconds"]:
        if not isinstance(spec.get(name), (int, float)) or not math.isfinite(spec[name]) or spec[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if spec['left_release_threshold'] >= 1 or spec['settle_window'] >= spec['settle_timeout']:
        raise ValueError("Invalid release threshold or settle window")
    if any(not spec['left_release_threshold'] < spec[k] <= 1 for k in
           ['left_grasp_command_threshold', 'left_grasp_feedback_threshold']):
        raise ValueError('Grasp thresholds must exceed release threshold and be <=1')
    profiles = yaml.safe_load(root_path(spec['server_config']).read_text())
    profile_map = spec.get('skill_profiles') or {'normal': spec['normal_profile'], 'recovery': spec['recovery_profile']}
    if set(profile_map) not in [set(['normal', 'recovery']), set(['normal','fallen']), set(['normal', 'front', 'multi', 'right'])]:
        raise ValueError('skill_profiles must contain normal/front/multi/right (or legacy normal/recovery)')
    spec['skill_profiles'] = profile_map
    spec['instructions'] = {'normal': spec['normal_instruction']}
    recovery_specs = spec.setdefault('recovery_skills', {})
    for label in profile_map:
        if label == 'normal':
            continue
        if label == 'recovery' and label not in recovery_specs:
            recovery_specs[label] = dict(arm='left', instruction=spec['recovery_instruction'], use_right_arm_entry=True)
        recovery = recovery_specs[label]
        if recovery.get('arm') not in ['left', 'right'] or type(recovery.get('use_right_arm_entry')) is not bool:
            raise ValueError(f'{label}: require explicit arm and use_right_arm_entry')
        if label not in ['front', 'recovery'] and recovery['use_right_arm_entry']:
            raise ValueError('Only front may use the existing front-specific right-arm entry')
        if not isinstance(recovery.get('instruction'), str) or not recovery['instruction'].strip():
            raise ValueError(f'{label}: missing training instruction')
        spec['instructions'][label] = recovery['instruction']
    if set(recovery_specs) != set(profile_map) - {'normal'}:
        raise ValueError('recovery_skills must match configured recovery profiles exactly')
    expected = {}
    for skill, profile in profile_map.items():
        block = profiles['adapters'][profile]
        adapter = block.get('adapter')
        if adapter != 'lingbot_vla' and (skill != 'fallen' or adapter != 'openpi'):
            raise ValueError(f'Unsupported adapter for {skill}: {adapter}')
        args = {**profiles.get('common', {}), **block.get('args', {})}
        if args.get('which_arm') != 'both' or type(args.get('execution_horizon')) is not int or args['execution_horizon']<=0:
            raise ValueError('Package checkpoints require both arms and a positive execution horizon')
        if adapter == 'openpi':
            checkpoint = root_path(args['checkpoint'])
            repo = root_path(args['model_repo_root'])
            if not (checkpoint / 'params').is_dir() or not (repo / 'src/openpi/training/config.py').is_file():
                raise ValueError(f'{skill}: missing OpenPI parameters or model repo')
            asset = checkpoint / 'assets' / args['asset_id'] / 'norm_stats.json'
            json.loads(asset.read_text())
            expected[skill] = dict(adapter=adapter, checkpoint=str(checkpoint), model_repo_root=str(repo), robot_norm_path=str(asset),
                                   **{k: args[k] for k in ('policy_config_name', 'asset_id', 'port', 'execution_horizon')})
            continue
        for name in ['checkpoint', 'training_config_path', 'robot_norm_path', 'qwen25_path']:
            p = root_path(args[name])
            if not p.exists():
                raise FileNotFoundError(f'{skill}: {name} not found: {p}')
            args[name] = str(p)
        checkpoint = Path(args['checkpoint'])
        if not (checkpoint / 'config.json').is_file() or not list(checkpoint.glob('*.safetensors')):
            raise ValueError(f'{skill} is not an exported HF checkpoint')
        json.loads((checkpoint / 'config.json').read_text())
        yaml.safe_load(Path(args['training_config_path']).read_text())
        json.loads(Path(args['robot_norm_path']).read_text())
        expected[skill] = {k: args[k] for k in ['checkpoint', 'training_config_path', 'robot_norm_path', 'port', 'execution_horizon']}
    if len({v['port'] for v in expected.values()}) != len(expected):
        raise ValueError('Every skill server requires a distinct port')
    if spec.get('qwen_service_url'):
        from urllib.parse import urlparse
        qwen_port = urlparse(spec['qwen_service_url']).port or 80
        if qwen_port in {v['port'] for v in expected.values()}:
            raise ValueError('Qwen HTTP port conflicts with a VLA server port')
    if len({v['robot_norm_path'] for v in expected.values()}) != len(expected):
        raise ValueError('Each trained skill requires its own normalization statistics')
    for key in ['vlm_python', 'vlm_prompt', 'vlm_model']:
        if not root_path(spec[key]).exists():
            raise FileNotFoundError(spec[key])
    if 'front' in profile_map or 'fallen' in profile_map:
        from vlm_test.skill_labels import validate_labels
        prompt_config = json.loads(root_path(spec['vlm_prompt']).read_text())
        labels=validate_labels(prompt_config.get('output_labels'))
        if set(labels)!=set(profile_map):raise ValueError('Prompt labels must match Skill profiles')
        if prompt_config.get('output_contract') != 'one_token':
            raise ValueError('Four-skill Demo requires a one_token Prompt')
    completion=spec.get('recovery_completion',{})
    if any(k not in recovery_specs or v not in ('released','held') for k,v in completion.items()):raise ValueError('Invalid recovery_completion')
    if any(v=='held' and k!='fallen' for k,v in completion.items()):raise ValueError('Held completion is specific to fallen bottle Recovery')
    if spec.get('handover_normal_resume_reference'):
        if set(profile_map)!={'normal','fallen'} or not spec['task_anchor']['enabled']:raise ValueError('Normal handover interpolation requires handover motion infrastructure')
        from .handover_resume import load_reference as load_resume_reference
        load_resume_reference(root_path(spec['handover_normal_resume_reference']))
    if spec.get('held_exit_evidence'):
        if spec['held_exit_evidence']!='any' or set(profile_map)!={'normal','fallen'}:raise ValueError('Invalid held exit evidence mode')
        if not spec.get('held_terminal_pose'):raise ValueError('Any evidence exit requires terminal-region configuration')
        success=json.loads(root_path(spec['handover_success_prompt']).read_text())
        if not success.get('skill_prompt'):raise ValueError('Missing handover success Prompt')
    if 'held_required_grasps' in spec:
        if type(spec['held_required_grasps']) is not int or spec['held_required_grasps']<1 or set(profile_map)!={'normal','fallen'}:raise ValueError('Invalid held_required_grasps')
    if 'held_terminal_pose' in spec:
        from .handover_completion import load_terminal
        terminal=spec['held_terminal_pose']
        load_terminal(str(root_path(terminal['reference'])))
        if any(type(terminal.get(k)) not in (int,float) or not math.isfinite(terminal[k]) or terminal[k]<=0 for k in ('joint_tolerance','position_tolerance')):raise ValueError('Invalid held terminal tolerances')
    if spec.get('preserve_eef_on_switch'):
        if spec['pre_recovery_release']['enabled']:raise ValueError('Preserve EEF forbids pre-Recovery release')
        if spec.get('closed_hand_entry')!='current' or set(profile_map)!={'normal','fallen'}:raise ValueError('Preserved closed-hand current entry is specific to handover')
    handover_release=spec.setdefault('handover_entry_release',{'enabled':False})
    if type(handover_release.get('enabled')) is not bool:raise ValueError('Invalid handover_entry_release.enabled')
    if handover_release['enabled']:
        if set(profile_map)!={'normal','fallen'} or not spec.get('preserve_eef_on_switch'):
            raise ValueError('Right-only entry release requires handover EEF-preserving configuration')
        for key in ('timeout','stable_seconds','open_threshold','arm_drift_tolerance'):
            value=handover_release.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid handover_entry_release.'+key)
        if handover_release['stable_seconds']>=handover_release['timeout']:
            raise ValueError('Invalid handover entry release timeout')
        if handover_release['open_threshold']>spec['task_anchor']['open_threshold']:
            raise ValueError('Handover release threshold exceeds entry open threshold')
    from .policy_handoff import validate as validate_policy_handoff
    handoff=spec.setdefault('recovery_policy_handoff',{'enabled':False})
    validate_policy_handoff(handoff)
    if handoff['enabled'] and set(profile_map)!={'normal','fallen'}:
        raise ValueError('Recovery policy handoff is specific to bottle handover')
    spec['expected_servers'] = expected
    return spec


def validate_deployment(path):
    from kuavo_deploy.config import load_kuavo_config
    resolved = root_path(path)
    cfg = load_kuavo_config(str(resolved))
    required = {
        'inference.policy_type': 'client',
        'inference.async_inference': False,
        'env.which_arm': 'both',
        'env.eef_type': 'qiangnao',
        'env.qiangnao_dof_needed': 1,
        'env.frame_alignment': False,
        'inference.safety_enabled': True,
    }
    mismatches = []
    for field, expected in required.items():
        section, key = field.split('.')
        actual = getattr(getattr(cfg, section), key)
        if type(actual) is not type(expected) or actual != expected:
            mismatches.append(f'  {field}: current={actual!r}, required={expected!r}')
    if mismatches:
        raise ValueError(f'Demo deployment config incompatible: {resolved}\n' + '\n'.join(mismatches))
    if not cfg.inference.go_bag_path or not Path(cfg.inference.go_bag_path).is_file():
        raise FileNotFoundError('The existing ArmMove startup requires a valid inference.go_bag_path')
    return cfg


class FreshVotes:
    """Consume every judgment in order, not every UI poll or every repeated status file."""
    def __init__(self, max_age=1.5, max_gap=2.5, labels=None):
        self.labels = set(labels) if labels is not None else {'normal', 'recovery', 'front', 'multi', 'right'}
        self.max_age, self.max_gap = max_age, max_gap
        self.lock = threading.RLock()
        self.last = None
        self.last_seen_mono = None
        self.streak = 0
        self.last_stamp_ns = -1
        self.epoch = None
        self.not_before_ros = float('-inf')
        self.last_event = 'waiting'
        self.window = deque(maxlen=3)

    def reset(self, not_before_ros=None):
        with self.lock:
            self.streak, self.last = 0, None
            self.window.clear()
            if not_before_ros is not None:
                self.not_before_ros = not_before_ros

    def feed(self, row, ros_now, mono_now):
        if row.get('event') != 'judgment':
            return
        with self.lock:
            self.last_event = row.get('status', 'invalid')
            frame = row.get('frame') or {}
            parsed = row.get('parsed')
            if (not row.get('accepted_current') or row.get('status') != 'accepted'
                    or not isinstance(parsed, dict) or set(parsed) != {'skill'}
                    or parsed['skill'] not in self.labels):
                self.streak, self.last = 0, None
                self.window.clear()
                return
            stamp, ns, received = frame.get('stamp_s'), frame.get('stamp_ns'), frame.get('received_mono')
            if (not all(isinstance(x, (int, float)) and math.isfinite(x) for x in [stamp, ns, received])
                    or stamp <= 0 or not -0.05 <= ros_now - stamp <= self.max_age
                    or not 0 <= mono_now - received <= self.max_age):
                self.streak, self.last = 0, None
                self.window.clear()
                self.last_event = 'stale_at_consumer'
                return
            epoch = frame.get('epoch')
            if type(epoch) is not int or self.epoch is not None and epoch < self.epoch:
                self.streak, self.last = 0, None
                self.window.clear()
                return
            if self.epoch != epoch:
                self.streak, self.last, self.last_stamp_ns = 0, None, -1
                self.window.clear()
                self.epoch = epoch
            if ns <= self.last_stamp_ns:
                return  # repeated logs/polls are not new votes
            self.last_stamp_ns = ns
            if stamp < self.not_before_ros:
                return
            if self.window and stamp-self.window[-1]['stamp_s']>self.max_gap:
                self.window.clear()
            count = row.get('package_count')
            count = count if type(count) is int and 0<=count<=6 else None
            self.window.append(dict(skill=parsed['skill'],stamp_s=stamp,package_count=count))
            if type(row.get('handover_ready')) is bool:self.window[-1]['handover_ready']=row['handover_ready']
            same = (self.last is not None and self.last['skill'] == parsed['skill']
                    and stamp - self.last['stamp_s'] <= self.max_gap)
            self.streak = self.streak + 1 if same else 1
            streak_start = self.last.get('streak_start_stamp_s', stamp) if same else stamp
            self.last = dict(skill=parsed['skill'], stamp_s=stamp, stamp_ns=ns, streak_start_stamp_s=streak_start,
                             received_mono=received, completed_at_utc=row.get('completed_at_utc'),package_count=count)
            self.last_seen_mono = mono_now

    def snapshot(self, ros_now, mono_now):
        with self.lock:
            fresh = (self.last is not None
                     and -0.05 <= ros_now - self.last['stamp_s'] <= self.max_age
                     and 0 <= mono_now - self.last['received_mono'] <= self.max_age)
            return dict(last=dict(self.last) if self.last else None, streak=self.streak,
                        fresh=fresh, last_seen_mono=self.last_seen_mono, last_event=self.last_event,
                        recent_votes=[dict(v) for v in self.window])


def expected_metadata(response, expected):
    adapter = expected.get('adapter', 'lingbot_vla')
    if not isinstance(response, dict) or response.get('error') or response.get('adapter') != adapter:
        raise RuntimeError('Unexpected model server adapter or metadata error')
    paths = ('checkpoint', 'training_config_path', 'robot_norm_path')
    if adapter == 'openpi':
        paths = ('checkpoint', 'model_repo_root')
        for name in ('policy_config_name', 'asset_id'):
            if response.get(name) != expected[name]:
                raise RuntimeError(f'Server {name} does not match the selected skill')
    for name in paths:
        if root_path(response.get(name, '')) != root_path(expected[name]):
            raise RuntimeError(f'Server {name} does not match the selected skill')
    if response.get('which_arm') != 'both' or response.get('execution_horizon') != expected.get('execution_horizon',25):
        raise RuntimeError('Server arm mode/horizon mismatch')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_monitor_vote(snapshot, normal_hits, recovery_hits):
    last = snapshot.get('last')
    return bool(snapshot.get('fresh') and last and last.get('skill') in ['normal', 'recovery', 'front', 'multi', 'right', 'fallen']
                and snapshot['streak'] >= (normal_hits if last['skill'] == 'normal' else recovery_hits))


def recovery_trigger(snapshot, recovery_hits=3):
    """Multi/right/fallen use 2 of the last 3 accepted frames; front uses a streak."""
    if not snapshot.get('fresh') or not snapshot.get('last'):return None
    label=snapshot['last']['skill']
    if label in ('front','recovery') and snapshot['streak']>=recovery_hits:
        return label
    recent=snapshot.get('recent_votes',[])[-3:]
    if len(recent)==3:
        for candidate in ('multi','right','fallen'):
            if candidate=='fallen':
                stamps=[v.get('stamp_s') for v in recent]
                if any(not isinstance(t,(int,float)) or not math.isfinite(t) for t in stamps) or len(set(stamps))!=3:continue
            if sum(v['skill']==candidate for v in recent)>=2:
                return candidate
    return None


class PostStopDecision:
    """Require fresh stable votes after the caller has reset the capture boundary."""
    def __init__(self, deadline, normal_hits, recovery_hits):
        self.deadline, self.normal_hits, self.recovery_hits = deadline, normal_hits, recovery_hits

    def evaluate(self, snapshot, now):
        if now >= self.deadline:
            raise TimeoutError('No stable post-stop normal/recovery classification before timeout')
        if stable_monitor_vote(snapshot, self.normal_hits, self.recovery_hits):
            return snapshot['last']['skill']
        return None


class RecoveryGripperCycle:
    """Per-attempt closure then release evidence; joint position does not prove object contact."""
    def __init__(self, spec):
        self.spec = dict(spec)
        for common, legacy in [('grasp_command_threshold', 'left_grasp_command_threshold'),
                               ('grasp_feedback_threshold', 'left_grasp_feedback_threshold'),
                               ('release_threshold', 'left_release_threshold')]:
            if common in spec:
                self.spec[legacy] = spec[common]
        self.stage = 'waiting_for_grasp'
        self.grasp_since = self.release_since = self.previous_time = None
        self.open_seen = False
        self.completed_cycles = 0

    def update(self, command, feedback, now):
        # `now` is the selected hand-feedback header stamp in the controller.
        if not math.isfinite(now) or self.previous_time is not None and now < self.previous_time:
            self.stage = 'waiting_for_grasp'
            self.open_seen = False
            self.grasp_since = self.release_since = None
            self.previous_time = None
            return self.stage
        if self.previous_time is not None and now == self.previous_time:
            # A new close command invalidates release even before the next sensor packet.
            if self.stage == 'released' and (command is None or
                    not all(math.isfinite(x) for x in (command, feedback)) or
                    command > self.spec['left_release_threshold'] or feedback > self.spec['left_release_threshold']):
                self.stage = 'grasp_observed'
                self.release_since = None
            return self.stage  # Repeated polls cannot accumulate stability.
        gap = self.previous_time is not None and now-self.previous_time > self.spec['max_observation_age']
        self.previous_time = now
        if gap:
            self.grasp_since = self.release_since = None
        if command is None:
            # Initial open feedback establishes a baseline, but cannot complete closure/release.
            if self.stage == 'waiting_for_grasp' and math.isfinite(feedback) and feedback <= self.spec['left_release_threshold']:
                self.open_seen = True
            self.grasp_since = self.release_since = None
            return self.stage
        if not all(math.isfinite(x) for x in (command, feedback)):
            self.grasp_since = self.release_since = None
            if self.stage == 'released':
                self.stage = 'grasp_observed'
            return self.stage
        opened = command <= self.spec['left_release_threshold'] and feedback <= self.spec['left_release_threshold']
        if self.stage == 'waiting_for_grasp':
            self.open_seen = self.open_seen or opened
            closed = (self.open_seen and command >= self.spec['left_grasp_command_threshold']
                      and feedback >= self.spec['left_grasp_feedback_threshold'])
            self.grasp_since = (now if self.grasp_since is None else self.grasp_since) if closed else None
            if self.grasp_since is not None and now-self.grasp_since >= self.spec['grasp_stable_seconds']:
                self.stage = 'grasp_observed'
        elif self.stage == 'released' and opened:
            # A confirmed cycle survives a slow inference gap while the hand remains open.
            return self.stage
        else:
            self.release_since = (now if self.release_since is None else self.release_since) if opened else None
            previous = self.stage
            self.stage = ('released' if self.release_since is not None
                          and now-self.release_since >= self.spec['release_stable_seconds'] else 'grasp_observed')
            if previous != 'released' and self.stage == 'released':
                self.completed_cycles += 1
        return self.stage


def recovery_arm_index(spec, label):
    if label not in spec['recovery_skills']:
        raise ValueError(f'Unknown recovery skill: {label}')
    return {'left': 7, 'right': 15}[spec['recovery_skills'][label]['arm']]


def recovery_completion_vote(snapshot, active, normal_hits, recovery_hits):
    # A completed recovery can expose another failure; do not issue Normal actions in between.
    return (active != 'normal' and stable_monitor_vote(snapshot, normal_hits, recovery_hits)
            and snapshot['last']['skill'] != active)


def recovery_exit_ready(cycle, feedback, snapshot, active, spec, state=None):
    """Shared successful-exit gate for front/multi/right, never a fault/stop handler."""
    if spec.get('recovery_completion',{}).get(active)=='held':
        required=spec.get('held_required_grasps',1)
        regrasp_ready=(required==1 or getattr(cycle,'confirmed_grasps',0)>=required and cycle.completed_cycles>=required-1 and getattr(cycle,'holding_valid',False))
        pose_ready=True
        if spec.get('held_terminal_pose'):
            from .handover_completion import terminal_ready
            pose_ready=terminal_ready(state,spec['held_terminal_pose'])
        if spec.get('held_exit_evidence')=='any':
            from .handover_completion import visual_ready
            evidence_ready=bool(snapshot.get('fresh') and (pose_ready or visual_ready(snapshot)))
        else:
            evidence_ready=bool(pose_ready and stable_monitor_vote(snapshot,spec['normal_hits'],spec['recovery_hits']) and snapshot['last']['skill']=='normal')
        return (regrasp_ready and evidence_ready and cycle.stage=='grasp_observed' and math.isfinite(feedback)
                and feedback>=spec['grasp_feedback_threshold'])
    return (cycle.stage == 'released' and cycle.completed_cycles >= 1
            and math.isfinite(feedback) and feedback <= spec.get('release_threshold', spec['left_release_threshold'])
            and recovery_completion_vote(snapshot, active, spec['normal_hits'], spec['recovery_hits']))



def recovery_motion_complete(cycle, feedback, snapshot, active, spec, state=None):
    """Stop release-based policies before waiting for visual completion votes.

    Keep explicitly configured held-object skills on their existing contract.
    This is a motion-stop gate, not a declaration of scene success.
    """
    if spec.get('recovery_completion',{}).get(active)=='held':
        return recovery_exit_ready(cycle,feedback,snapshot,active,spec,state)
    return (cycle.stage=='released' and cycle.completed_cycles>=1
            and math.isfinite(feedback)
            and feedback<=spec.get('release_threshold',spec['left_release_threshold']))

def resolve_recovery_entry(selected, prepare_and_verify, clock, deadline, emit):
    """Re-plan changed recovery labels before any policy actions are submitted."""
    while selected != 'normal':
        if clock() >= deadline:
            raise TimeoutError('Recovery scene kept changing during entry; no policy action submitted')
        verified = prepare_and_verify(selected, deadline)
        if clock() >= deadline:
            raise TimeoutError('Recovery entry verification deadline exceeded')
        if verified not in ('normal', 'front', 'multi', 'right'):
            raise ValueError(f'Invalid verified recovery skill: {verified}')
        if verified == selected:
            return selected
        emit('state', state='RECOVERY_RESELECT_PENDING', previous_skill=selected, requested_skill=verified)
        selected = verified
    return 'normal'
