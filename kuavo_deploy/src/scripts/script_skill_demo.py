#!/usr/bin/env python3
"""Automatic Normal -> Recovery -> Normal demo. Preflight never imports ROS/SDK.

Robot execution is only entered with --execute. No model/robot is started on import.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import deque
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kuavo_deploy.utils.feedback_time import latest_stamp, validate_stamp
from kuavo_deploy.utils.skill_demo import FreshVotes, expected_metadata, load_demo, root_path, validate_deployment, stable_monitor_vote, recovery_trigger, RecoveryGripperCycle, recovery_arm_index, recovery_completion_vote, recovery_exit_ready


class Audit:
    def __init__(self, directory):
        self.directory = directory
        self.lock = threading.Lock()
        self.file = (directory / 'decisions.jsonl').open('x')

    def emit(self, event, **fields):
        with self.lock:
            row = dict(event=event, wall_s=time.time(), mono_s=time.monotonic(), **fields)
            self.file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            self.file.flush()


class OwnedProcesses:
    """Only processes started by this demo are terminated; never kill an existing server."""
    def __init__(self, audit):
        self.items, self.audit = [], audit

    def start(self, name, command, env):
        log = (self.audit.directory / (name + '.log')).open('x')
        try:
            proc = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            log.close()
            raise
        self.items.append((name, proc, log))
        self.audit.emit('process_started', name=name, pid=proc.pid)  # token is not logged

    def check(self):
        for name, proc, _ in self.items:
            if proc.poll() is not None:
                raise RuntimeError(f'{name} exited ({proc.returncode}); see its demo log')

    def close(self):
        for _, proc, _ in self.items:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for name, proc, log in self.items:
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=3)
            log.close()
            self.audit.emit('process_finished', name=name, returncode=proc.returncode)


class MonitorReader(threading.Thread):
    def __init__(self, root, votes, ros_clock, stop, audit, voting_allowed=None):
        super().__init__(name='skill-vlm-reader', daemon=True)
        self.root, self.votes, self.ros_clock, self.stop, self.audit = root, votes, ros_clock, stop, audit
        self.error = None
        self.voting_allowed = voting_allowed or (lambda: True)

    def run(self):
        try:
            path, offset, partial = None, 0, b''
            while not self.stop.wait(.05):
                if path is None:
                    files = list(self.root.glob('*/events.jsonl'))
                    if not files:
                        continue
                    if len(files) != 1:
                        raise RuntimeError('More than one monitor session in this demo directory')
                    path = files[0]
                with path.open('rb') as f:
                    f.seek(offset)
                    data = f.read(1 << 20)
                    offset = f.tell()
                parts = (partial + data).split(b'\n')
                partial = parts.pop()
                for line in parts:
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get('event') == 'judgment':
                        authorized = self.voting_allowed()
                        if authorized:
                            self.votes.feed(row, self.ros_clock(), time.monotonic())
                        self.audit.emit('vlm_vote', source=str(path), frame=row.get('frame'),
                                        parsed=row.get('parsed'), handover_ready=row.get('handover_ready'),handover_error=row.get('handover_error'), accepted_by_monitor=row.get('accepted_current'),
                                        switching_authorized=authorized,
                                        votes=self.votes.snapshot(self.ros_clock(), time.monotonic()))
                    elif row.get('event') == 'heartbeat' and row.get('camera_rejection'):
                        self.votes.reset()
                        self.audit.emit('vlm_votes_reset', reason=row['camera_rejection'])
                    elif row.get('event') == 'presentation_dropped':
                        self.votes.reset()
                        self.audit.emit('vlm_votes_reset', reason='result_expired_before_presentation')
                    elif row.get('event') in ['worker_error', 'session_finished']:
                        raise RuntimeError(f"Monitor terminated: {row.get('error') or row['event']}")
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.audit.emit('monitor_reader_error', error=self.error)


class SkillClients:
    """Existing PolicyClient on private demo servers, with strict reset/metadata checks."""
    def __init__(self, spec, token):
        import zmq
        from kuavo_deploy.kuavo_service.client import PolicyClient
        self.zmq, self.spec, self.clients = zmq, spec, {}
        for skill in spec['expected_servers']:
            client = PolicyClient(host='127.0.0.1', port=spec['expected_servers'][skill]['port'],
                                  task_prompt=spec['instructions'][skill])
            client.policy.api_token = token
            self.clients[skill] = client
            self.socket_options(client, 2000)

    def socket_options(self, client, timeout):
        for option, value in [(self.zmq.LINGER, 0), (self.zmq.SNDTIMEO, 2000), (self.zmq.RCVTIMEO, timeout)]:
            client.policy.socket.setsockopt(option, value)

    def rpc(self, skill, endpoint):
        client = self.clients[skill]
        response = client.policy.call_endpoint(endpoint, requires_input=False)
        if not isinstance(response, dict) or response.get('error') or response.get('status') != 'ok':
            raise RuntimeError(f'{skill} {endpoint} failed: {response}')
        return response

    def ready(self, skill):
        client = self.clients[skill]
        try:
            response = self.rpc(skill, 'metadata')
            expected_metadata(response, self.spec['expected_servers'][skill])
            return True
        except self.zmq.ZMQError:
            client.policy.socket.close(linger=0)
            client.policy._init_socket()
            self.socket_options(client, 2000)
            return False

    def arm(self):
        for skill, client in self.clients.items():
            self.socket_options(client, self.spec['rpc_timeout_ms'])
            self.rpc(skill, 'reset')

    def reset(self, skill):
        self.rpc(skill, 'reset')  # unlike PolicyClient.reset(), errors MUST NOT be swallowed

    def action(self, skill, observation):
        return self.clients[skill].select_action(observation)

    def close(self):
        for client in self.clients.values():
            client.policy.socket.close(linger=0)
            client.policy.context.term()


def set_progress_condition(clients, instruction, phase, current, emit):
    """Clear pending policy actions before changing the Normal phase prompt."""
    if phase == current:
        return current
    from progress_conditioned.train_handover import phase_prompt
    prompt = phase_prompt(instruction, phase)
    clients.reset('normal')
    clients.clients['normal'].task_prompt = prompt
    emit('progress_condition_changed', phase=phase, prompt=prompt, old_action_cache_cleared=True)
    return phase


def execute(deploy_config, spec):
    """All ROS, model-server, and actuator work is confined to this explicit path."""
    from datetime import datetime, timezone
    cfg = validate_deployment(deploy_config)
    directory = ROOT / spec.get('output_root','outputs/skill_demo') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory.mkdir(parents=True, exist_ok=False)
    audit = Audit(directory)
    (directory / 'settings.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2))
    source_files=[Path(__file__),root_path('kuavo_deploy/utils/skill_demo.py'),root_path('kuavo_deploy/utils/transition_safety.py'),root_path('kuavo_deploy/utils/paired_motion.py'),root_path(spec['vlm_prompt'])]
    if spec.get('handover_success_prompt'):
        source_files += [root_path(spec['handover_success_prompt']),root_path('kuavo_deploy/utils/handover_completion.py'),root_path(spec['held_terminal_pose']['reference'])]
    if spec.get('handover_normal_resume_reference'):
        source_files += [root_path(spec['handover_normal_resume_reference']),root_path('kuavo_deploy/utils/handover_resume.py')]
    if spec.get('preserve_eef_on_switch'):
        source_files += [root_path('kuavo_deploy/utils/handover_entry.py'),root_path('kuavo_deploy/utils/bag_initial_entry.py')]
    if spec.get('handover_entry_release',{}).get('enabled'):
        source_files += [root_path('kuavo_deploy/utils/recovery_release.py')]
    if spec.get('recovery_policy_handoff',{}).get('enabled'):
        source_files += [root_path('kuavo_deploy/utils/policy_handoff.py')]
    if spec.get('recovery_entry_mode')=='visual_precontact':
        entry=spec['precontact_entry']
        source_files += [root_path('kuavo_deploy/utils/precontact_entry.py'),root_path(entry['camera_file']),root_path(entry['urdf'])]
        for path in entry['banks'].values():
            source_files.append(root_path(path))
            bank=json.loads(root_path(path).read_text())
            if bank.get('review_file'):source_files.append(root_path(bank['review_file']))
            if bank.get('schema')==3:source_files.append(root_path('kuavo_deploy/utils/handover_entry_distribution.py'))
            source_files += [root_path(r['reference_image']) for r in bank.get('candidates',[]) if r.get('reference_image')]
    audit.emit('runtime_source_hashes',files={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files if p.is_file()})
    children = OwnedProcesses(audit)
    stop, paused, reader_stop = threading.Event(), threading.Event(), threading.Event()
    clients, reader, arm = None, None, None
    qwen_client = None
    service_lease = None
    token = uuid.uuid4().hex
    votes = FreshVotes(spec['max_vlm_result_age'], spec['max_vote_gap_seconds'], labels=spec['expected_servers'])
    recovery_labels = set(spec['expected_servers']) - {'normal'}
    pending_switch = None
    anchor_cfg = spec.get('task_anchor', {'enabled': False})
    entry_mode = spec.get('recovery_entry_mode', 'anchor')
    initial_references = {}
    multi_entry_target = None
    multi_exit_reference = None
    handover_resume_reference = None
    first_recovery_action = None
    policy_handoff = None
    operator_pause_started = None
    withdrawal_deadline = None
    withdrawal_source = None
    anchor_memory = anchor_tail = anchor_transition = None
    resume_check = None
    phase_gate = None
    phase_enabled_seen = False
    phase_boundary = 0.
    phase_revision_seen = 0
    # Scene votes are eligible throughout Normal, independently of A2/gripper cycles.
    last_action = None
    timing_env_before = os.environ.get('KUAVO_PROGRESS_MONITOR_TIMESTAMPS')
    print(f'AUTOMATIC SKILL DEMO logs: {directory}', flush=True)

    def stop_handler(*_):
        stop.set()
        if arm is not None:
            for manager in [arm.env.control_signal_manager, arm.env.obs_buffer.control_signal_manager]:
                manager.stop_flag.set()

    def pause_handler(*_):
        paused.clear() if paused.is_set() else paused.set()

    def install_signals():
        for sig in [signal.SIGINT, signal.SIGTERM, signal.SIGUSR2]:
            signal.signal(sig, stop_handler)
        signal.signal(signal.SIGUSR1, pause_handler)

    install_signals()
    try:
        progress_gate = progress_monitor = None
        progress_current = None
        progress_wait_started = None
        progress_cfg = spec.get('progress_experiment', {'enabled': False})
        if progress_cfg.get('enabled'):
            from progress_monitor.handover_runtime import HandoverMonitor, PhaseGate
            progress_monitor = HandoverMonitor(root_path(progress_cfg['head']), root_path(progress_cfg['weights']), progress_cfg['weights_sha256'])
            progress_gate = PhaseGate(progress_cfg['confidence'], progress_cfg['stable_frames'])
            audit.emit('progress_monitor_started', classes=['P0', 'P1', 'P2', 'P3', 'P4'],
                       classifier=str(root_path(progress_cfg['head'])), weights=str(root_path(progress_cfg['weights'])),
                       preprocessing='PIL bicubic 224; differs from offline ffmpeg scale',
                       note='Exploratory model; confidence does not establish OOD detection or holding')
        if spec.get('multi_normal_handoff_reference'):
            from kuavo_deploy.utils.normal_handoff import load_handoff
            multi_exit_reference=load_handoff(root_path(spec['multi_normal_handoff_reference']),
                cfg.env.limits['joint_q']['min'],cfg.env.limits['joint_q']['max'])
            audit.emit('multi_exit_normal_handoff_reference',**multi_exit_reference)
        if spec.get('multi_return_to_bag_last',False):
            from kuavo_deploy.utils.bag_initial_entry import load_last_command
            multi_exit_reference=load_last_command(cfg.inference.go_bag_path,
                cfg.env.limits['joint_q']['min'],cfg.env.limits['joint_q']['max'])
            audit.emit('multi_exit_bag_reference',**multi_exit_reference)
        if spec.get('handover_normal_resume_reference'):
            from kuavo_deploy.utils.handover_resume import load_reference as load_resume_reference
            handover_resume_reference=load_resume_reference(root_path(spec['handover_normal_resume_reference']),cfg.env.limits['joint_q']['min'],cfg.env.limits['joint_q']['max'])
            audit.emit('handover_normal_resume_reference',**handover_resume_reference)
        entry_cfg = spec['recovery_right_arm_entry']
        entry_reference = None
        if entry_cfg['enabled']:
            from kuavo_deploy.utils.recovery_entry import load_bag_right_reference
            joint_source = cfg.env.obs_key_map['joint_q']
            entry_reference = load_bag_right_reference(entry_cfg['bag_path'], joint_source['topic'],
                joint_source['handle']['params']['slice'], cfg.env.limits['joint_q']['min'],
                cfg.env.limits['joint_q']['max'])
            audit.emit('right_arm_entry_reference', **entry_reference)
        if entry_mode == 'approach_center':
            from kuavo_deploy.utils.approach_entry import load_reference
            for skill,path in spec['approach_center_references'].items():
                initial_references[skill]=load_reference(path,skill,cfg.env.limits['joint_q']['min'],cfg.env.limits['joint_q']['max'])
                audit.emit('approach_center_reference',skill=skill,**initial_references[skill])
        if entry_mode == 'bag_initial':
            from kuavo_deploy.utils.bag_initial_entry import load_reference
            joint_source = cfg.env.obs_key_map['joint_q']
            for skill, path in spec['recovery_initial_bags'].items():
                initial_references[skill] = load_reference(path, joint_source['topic'],
                    joint_source['handle']['params']['slice'], cfg.env.limits['joint_q']['min'],
                    cfg.env.limits['joint_q']['max'])
                audit.emit('bag_initial_reference', skill=skill, **initial_references[skill])
        if spec.get('qwen_service_url'):
            from vlm_test.qwen_service import RemoteQwenAdapter
            qwen_client = RemoteQwenAdapter(spec['qwen_service_url'], root_path(spec['vlm_model']), spec['vlm_precision'])
            if ('front' in spec['expected_servers'] or 'fallen' in spec['expected_servers']) and not qwen_client.one_token_supported:
                raise RuntimeError('Restart qwen_service to enable the four-class one-token protocol')
            audit.emit('qwen_service_ready', url=spec['qwen_service_url'], owned_by_demo=False)
        if spec.get('skill_service_manifest'):
            import fcntl
            manifest = root_path(spec['skill_service_manifest'])
            if not manifest.is_file():
                raise RuntimeError('Start python -m vlm_test.skill_service and wait for Skills ready first')
            service_lease = manifest.with_suffix('.client.lock').open('a')
            fcntl.flock(service_lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            service = json.loads(manifest.read_text())
            if service['expected_servers'] != spec['expected_servers']:
                raise RuntimeError('Persistent checkpoint configuration differs from Demo configuration')
            token = service['token']
            clients = SkillClients(spec, token)
            if not all(clients.ready(skill) for skill in spec['expected_servers']):
                raise RuntimeError('Persistent VLA service unavailable; restart skill_service')
            audit.emit('skill_service_connected', manifest=str(manifest), owned_by_demo=False)
        else:
            from kuavo_server.launch import build_serve_argv, load_config, wrap_with_env
            launch_cfg = load_config(root_path(spec['server_config']))
            if entry_mode in ('bag_initial','visual_precontact','approach_center','current'):
                launch_cfg['adapters'][spec['skill_profiles']['normal']]['args']['progress_monitor'] = False
            from kuavo_deploy.utils.skill_startup import start_sequential
            clients = SkillClients(spec, token)
            def start_skill(skill):
                profile = spec['skill_profiles'][skill]
                command = build_serve_argv(profile, launch_cfg, ['--api_token', token])
                command = wrap_with_env(command, launch_cfg['adapters'][profile].get('env', {}))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec['vla_gpu']))
                children.start(skill + '_server', command, env)
            if not start_sequential(spec['expected_servers'], start_skill, clients.ready,
                                    children.check, stop, time.monotonic,
                                    spec['startup_timeout'], audit.emit):
                return
        monitor_root = directory / 'monitor'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec['vlm_gpu']), OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
        monitor_extra = ['--qwen-service-url', spec['qwen_service_url']] if spec.get('qwen_service_url') else []
        if spec.get('handover_success_prompt'):
            monitor_extra += ['--handover-prompt',str(root_path(spec['handover_success_prompt']))]
        if spec.get('multi_confirmation',{}).get('enabled'):
            monitor_extra += ['--count-prompt',str(root_path(spec['multi_confirmation']['count_prompt']))]
        children.start('vlm_monitor', [str(root_path(spec['vlm_python'])), '-u', '-m', 'vlm_test.passive_vlm_monitor',
                                     '--deploy-config', str(deploy_config), '--output-root', str(monitor_root),
                                     '--prompt', str(root_path(spec['vlm_prompt'])), '--precision', spec['vlm_precision'],
                                     '--model-path', str(root_path(spec['vlm_model'])),
                                     '--max-result-age', str(spec['max_vlm_result_age'])] + monitor_extra, env)
        if clients is None:
            clients = SkillClients(spec, token)
        deadline = time.monotonic() + spec['startup_timeout']
        ready = set()
        while not stop.is_set() and len(ready) != len(spec['expected_servers']):
            children.check()
            for skill in spec['expected_servers']:
                if skill not in ready and clients.ready(skill):
                    ready.add(skill)
                    audit.emit('server_ready', skill=skill, expected=spec['expected_servers'][skill])
            if time.monotonic() > deadline:
                raise TimeoutError('Model servers did not become ready before startup timeout')
            stop.wait(.2)
        if stop.is_set():
            return
        if anchor_cfg['enabled'] and entry_mode == 'anchor':
            from kuavo_deploy.utils.task_anchor import ArmMemory, ProgressTail, history_rules
            progress = clients.rpc('normal', 'metadata').get('progress_monitor', {})
            if not progress.get('enabled') or progress.get('log_path') != str(root_path(anchor_cfg['progress_log'])):
                raise RuntimeError('Restart skill_service with the configured Normal Progress Monitor enabled/log path')
            anchor_memory = ArmMemory(anchor_cfg, audit.emit)
            anchor_tail = ProgressTail(root_path(anchor_cfg['progress_log']))
            os.environ['KUAVO_PROGRESS_MONITOR_TIMESTAMPS'] = '1'
            audit.emit('anchor_configuration', mode='current_run_history', rules=history_rules(anchor_cfg))
        if phase_gate is not None:
            os.environ['KUAVO_PROGRESS_MONITOR_TIMESTAMPS'] = '1'
        clients.arm()
        # Reuse exactly the normal deployment environment; never reset it on a skill switch.
        import rospy
        import numpy as np
        from kuavo_deploy.src.scripts.script import ArmMove
        from kuavo_deploy.utils.logging_utils import setup_logger
        os.environ['KUAVO_PROGRESS_MONITOR_TIMESTAMPS'] = '1'
        arm = ArmMove(cfg)
        install_signals()  # ArmMove installs its own USR handlers; this task owns its lifecycle.
        env = arm.env
        log = setup_logger('model', logging.INFO)
        ros_now = lambda: rospy.Time.now().to_sec()
        reader = MonitorReader(monitor_root, votes, ros_now, reader_stop, audit,
                               voting_allowed=lambda: phase_gate is None or (phase_gate.enabled and phase_enabled_seen and phase_revision_seen == phase_gate.revision))
        reader.start()
        monitor_resume_serial = 0
        active = 'normal'
        transition_holding = False
        unified=spec.get('failure_policy',{}).get('enabled',False)
        same_failure_retries={}

        def scene_label(scene,boundary=float('-inf')):
            from kuavo_deploy.utils.failure_policy import classify
            return classify(scene,boundary,spec['max_vote_gap_seconds'],
                            spec.get('multi_confirmation',{}).get('enabled',False))

        def monitor_ready(scene):
            return scene_label(scene) is not None if unified else stable_monitor_vote(scene,spec['normal_hits'],spec['recovery_hits'])

        def sync_phase_gate():
            nonlocal phase_revision_seen, phase_enabled_seen, phase_boundary
            if phase_gate is None:
                return
            changed = phase_enabled_seen != phase_gate.enabled or phase_revision_seen != phase_gate.revision
            phase_revision_seen = phase_gate.revision
            boundary = ros_now() if changed else phase_boundary
            phase_boundary = boundary
            if changed:
                votes.reset(boundary)
                phase_enabled_seen = phase_gate.enabled
                audit.emit('state', state='A2_OBSERVED_VLM_ENABLED' if phase_gate.enabled else 'WAITING_FOR_A2',
                           cycle=phase_gate.cycle, not_before_ros=boundary,
                           evidence=dict(process=phase_gate.last_process, hand_stage=phase_gate.hand.stage,
                                         completed_cycles=phase_gate.hand.completed_cycles))

        def snapshot():
            current = votes.snapshot(ros_now(), time.monotonic())
            if phase_gate is not None and not phase_gate.enabled:
                current.update(last=None, fresh=False, streak=0)
            return current

        def guard(require_monitor=True):
            nonlocal monitor_resume_serial,first_recovery_action
            if stop.is_set() or rospy.is_shutdown() or env.control_signal_manager.stop_flag.is_set():
                raise InterruptedError('Demo stop requested')
            children.check()
            if reader.error:
                raise RuntimeError(reader.error)
            if not paused.is_set() and (transition_holding or (phase_gate is not None and phase_gate.pending)):
                previous = getattr(env, 'last_safety_sent_arm_command', None)
                if previous is not None:
                    latest_stamp(env.obs_buffer.obs_buffer_data,'joint_q',env.obs_buffer._progress_lock,
                                 ros_now,spec['max_observation_age'])
                    env.safe_control_arm(list(previous))  # Repeat last SENT target, never follow sagging feedback.
            sync_phase_gate()
            s = snapshot()
            if require_monitor and phase_gate is not None and phase_gate.enabled and phase_gate.pending:
                end_a2 = time.monotonic()+spec['monitor_recovery_timeout']
                audit.emit('state', state='WAITING_FOR_POST_A2_VLM')
                while phase_gate.enabled:
                    guard(require_monitor=False)
                    observations()
                    s = snapshot()
                    if monitor_ready(s):
                        phase_gate.pending=False
                        audit.emit('state', state='POST_A2_VLM_READY', evidence=s)
                        break
                    if time.monotonic()>end_a2:
                        raise TimeoutError('No fresh stable VLM judgments after switch authorization')
                    stop.wait(.05)
            if require_monitor and (phase_gate is None or phase_gate.enabled) and (s['last_seen_mono'] is None or time.monotonic() - s['last_seen_mono'] > spec['monitor_loss_timeout']):
                audit.emit('state', state='WAITING_FOR_VLM', active_skill=active)
                log.warning('VLM unavailable: pausing new action submissions; waiting for fresh stable judgments')
                clients.reset(active)
                if anchor_memory is not None:
                    anchor_memory.clear('monitor_unavailable')
                votes.reset(ros_now())
                wait_vlm_started=time.monotonic()
                deadline_vlm = wait_vlm_started + spec['monitor_recovery_timeout']
                while True:
                    guard(require_monitor=False)  # stop/process failures still exit immediately
                    s = snapshot()
                    if monitor_ready(s):
                        if first_recovery_action is not None and operator_pause_started is None:first_recovery_action+=time.monotonic()-wait_vlm_started
                        monitor_resume_serial += 1
                        audit.emit('state', state='VLM_AVAILABLE', active_skill=active, evidence=s)
                        log.info('Fresh stable VLM judgments restored; re-evaluating skill before new inference')
                        break
                    if time.monotonic() >= deadline_vlm:
                        raise TimeoutError('VLM did not recover while action submission was paused')
                    stop.wait(.05)
            return s

        def observations():
            # Source timestamps are checked before reading and again before action submission.
            for key in ['head_cam_h', 'wrist_cam_l', 'wrist_cam_r', 'joint_q', 'gripper']:
                latest_stamp(env.obs_buffer.obs_buffer_data,key,env.obs_buffer._progress_lock,
                             ros_now,spec['max_observation_age'])
            obs = env.get_obs()
            state = obs['observation.state'].detach().cpu().numpy().reshape(-1)
            if state.shape != (16,) or not np.all(np.isfinite(state)):
                raise RuntimeError('Expected finite 16-D measured state')
            if anchor_memory is not None and active == 'normal':
                for row in anchor_tail.poll():
                    prediction = anchor_memory.prediction(row, time.time())
                    if prediction is not None and phase_gate is not None:
                        phase_gate.progress(prediction)
                    if prediction is not None and resume_check is not None:
                        process = prediction['process']
                        if process == 'P1':
                            raise RuntimeError('Normal restarted P1 after Recovery; continuation refused')
                        resume_check['hits'] = resume_check['hits'] + 1 if process in resume_check['expected'] else 0
                timing = obs.get('_progress_monitor_observation', {})
                stamp = timing.get('state_timestamps', {}).get('joint_q')
                if stamp is None or not -0.05 <= ros_now()-stamp <= spec['max_observation_age']:
                    raise RuntimeError('Missing/stale selected joint timestamp for anchor memory')
                anchor_memory.sample(stamp, state.tolist(), time.time())
            if phase_gate is not None and active == 'normal':
                hand_stamp = float(obs['_progress_monitor_observation']['state_timestamps']['gripper'])
                phase_gate.observe(hand_stamp,float(state[7]),float(last_action[7]) if last_action is not None else None)
                sync_phase_gate()
            return obs, state

        def still():
            samples = deque()
            end = time.monotonic() + spec['settle_timeout']
            while time.monotonic() < end:
                guard()
                _, state = observations()
                q = np.concatenate([state[:7], state[8:15]])
                t = time.monotonic()
                samples.append((t, q))
                while len(samples) > 2 and t - samples[1][0] >= spec['settle_window']:
                    samples.popleft()
                if t - samples[0][0] >= spec['settle_window']:
                    qs = np.stack([v for _, v in samples])
                    speed = max(float(np.max(np.abs(b[1] - a[1]))) / max(b[0] - a[0], .001)
                                for a, b in zip(samples, list(samples)[1:]))
                    if float(np.max(np.ptp(qs, axis=0))) <= spec['settle_max_joint_delta'] and speed <= spec['settle_max_joint_velocity']:
                        audit.emit('measured_arm_settled', window=spec['settle_window'], max_velocity=speed)
                        return
                stop.wait(.05)
            raise TimeoutError('Measured arm did not settle; skill switch refused')

        def right_arm_entry():
            from kuavo_deploy.utils.recovery_entry import move_right_arm

            def read_arm():
                buf = env.obs_buffer.obs_buffer_data['joint_q']
                if not buf['data'] or not buf['timestamp']:
                    raise RuntimeError('No arm feedback during right-arm entry')
                stamp, q = float(buf['timestamp'][-1]), list(buf['data'][-1])
                if not np.isfinite(stamp) or not -0.05 <= ros_now() - stamp <= spec['max_observation_age']:
                    raise RuntimeError('Stale/foreign-clock arm feedback during right-arm entry')
                if len(q) != 14 or any(not lo <= value <= hi for value, lo, hi in
                                      zip(q, cfg.env.limits['joint_q']['min'], cfg.env.limits['joint_q']['max'])):
                    raise RuntimeError('Measured arm outside configured joint limits during right-arm entry')
                return stamp, q

            def check_motion():
                guard()
                while paused.is_set():
                    guard()
                    stop.wait(.05)

            audit.emit('state', state='RIGHT_ARM_PREPOSITIONING', requested_skill='front')
            log.info('Moving right arm to first measured bag pose; left target held, no hand commands')
            def entry_event(event, **fields):
                audit.emit(event, **fields)
                if event in ['right_arm_entry_feedback', 'right_arm_entry_timeout']:
                    log.info('Right-arm arrival: joint=%s max_error=%.4f rad tolerance=%.4f rad remaining=%.1fs',
                             fields['worst_joint'], fields['max_error_rad'], fields['arrival_tolerance'],
                             fields.get('remaining_seconds', 0.))
            move_right_arm(entry_reference, entry_cfg, read_arm, env.safe_control_arm, check_motion,
                           stop.wait, time.monotonic, entry_event,
                           previous_command=env.last_safety_sent_arm_command)
            still()
            audit.emit('state', state='RIGHT_ARM_READY')

        if anchor_cfg['enabled']:
            from kuavo_deploy.utils.task_anchor import AnchorTransition, move_arm

            def anchor_read():
                # No new camera reads or model calls in the 100 Hz trajectory loop.
                values = []
                stamps = []
                for key, size in [('joint_q', 14), ('gripper', 2)]:
                    with env.obs_buffer._progress_lock:
                        original = env.obs_buffer.obs_buffer_data.get(key)
                        buf = None if not original or not original['timestamp'] or not original['data'] else {'timestamp':[original['timestamp'][-1]],'data':[list(original['data'][-1])]}
                    if not buf or not buf['timestamp'] or not buf['data']:
                        raise RuntimeError('Missing anchor feedback: ' + key)
                    stamp = float(buf['timestamp'][-1])
                    value = np.asarray(buf['data'][-1], dtype=float).reshape(-1)
                    validate_stamp(stamp,ros_now,spec['max_observation_age'],entry_mode+':'+key)
                    now=ros_now()
                    if value.size != size or not np.all(np.isfinite(value)):
                        print(
                            f'[anchor feedback] key={key} value={value.tolist()} '
                            f'size={value.size} expected_size={size} '
                            f'finite={bool(np.all(np.isfinite(value)))} '
                            f'stamp={stamp:.9f} ros_now={now:.9f} '
                            f'age_seconds={now-stamp:.6f} '
                            f'allowed_age=[-0.05, {spec["max_observation_age"]}]',
                            flush=True,
                        )
                        raise RuntimeError('Invalid/stale anchor feedback: ' + key)
                    values.append(value.tolist())
                    stamps.append(stamp)
                q, hands = values
                # qiangnao callback already normalizes feedback by 100. Preserve continuous values.
                return stamps[0], q[:7] + [hands[0]] + q[7:] + [hands[1]]

            def anchor_guard():
                guard(require_monitor=False)
                for key in ('head_cam_h', 'wrist_cam_l', 'wrist_cam_r'):
                    with env.obs_buffer._progress_lock:
                        buf = env.obs_buffer.obs_buffer_data.get(key)
                        stamp = float(buf['timestamp'][-1]) if buf and buf['timestamp'] else None
                    if stamp is None or not np.isfinite(stamp) or not -0.05 <= ros_now()-stamp <= spec['max_observation_age']:
                        raise RuntimeError(f'Missing/stale camera feedback during {entry_mode} motion: {key}')
                if paused.is_set():
                    raise InterruptedError('Paused during anchor motion; re-plan required')
                if time.monotonic()-started > spec['demo_timeout']:
                    raise TimeoutError('Demo deadline during anchor motion')

            def anchor_move(side, target):
                from kuavo_deploy.utils.motion_monitor import move_with_fresh_vision
                context = f'{entry_mode}:{side}'
                _, initial = anchor_read()
                previous = getattr(env, 'last_safety_sent_arm_command', None)
                hold_command = list(previous) if previous is not None else initial[:7] + initial[8:15]
                held_start = 8 if side == 'left' else 0
                def motion_check():
                    anchor_guard()
                    _, measured = anchor_read()
                    if max(abs(a-b) for a,b in zip(measured[held_start:held_start+7],
                                                   initial[held_start:held_start+7])) > anchor_cfg['motion']['left_hold_tolerance']:
                        raise RuntimeError(f'Held arm drifted during {context}; original hold target retained')
                def monitor_healthy():
                    seen = snapshot()['last_seen_mono']
                    return seen is not None and 0 <= time.monotonic()-seen <= anchor_cfg.get('motion_vlm_loss_timeout', 3.)
                def replan(check):
                    move_arm(side, target, anchor_cfg, anchor_read, env.safe_control_arm, check,
                             stop.wait, time.monotonic, audit.emit,
                             cfg.env.limits['joint_q']['min'], cfg.env.limits['joint_q']['max'],
                             hold_command=hold_command)
                move_with_fresh_vision(replan, lambda: snapshot()['fresh'], motion_check,
                                       anchor_read, stop, time.monotonic,
                                       spec['monitor_recovery_timeout'], audit.emit, context,
                                       open_threshold=anchor_cfg['open_threshold'], healthy=monitor_healthy)

            def anchor_move_both(target, held=False, gripper_check=None):
                if held:
                    from kuavo_deploy.utils.handover_resume import holding_guard
                    _,hand_state=anchor_read()
                    gripper_check=holding_guard(float(hand_state[7]),spec['grasp_feedback_threshold'])
                    gripper_check(hand_state)
                from kuavo_deploy.utils.paired_motion import move_both
                from kuavo_deploy.utils.motion_monitor import move_with_fresh_vision
                def healthy():
                    seen=snapshot()['last_seen_mono']
                    return seen is not None and 0<=time.monotonic()-seen<=anchor_cfg.get('motion_vlm_loss_timeout',3.)
                def replan(check):
                    move_both(target,anchor_cfg,anchor_read,env.safe_control_arm,check,
                              stop.wait,time.monotonic,audit.emit,
                              cfg.env.limits['joint_q']['min'],cfg.env.limits['joint_q']['max'],
                              previous_command=getattr(env,'last_safety_sent_arm_command',None),gripper_check=gripper_check)
                move_with_fresh_vision(replan,lambda:snapshot()['fresh'],anchor_guard,anchor_read,
                                       stop,time.monotonic,spec['monitor_recovery_timeout'],audit.emit,
                                       entry_mode+':both',open_threshold=anchor_cfg['open_threshold'],healthy=healthy,gripper_check=gripper_check)

            anchor_transition = AnchorTransition(anchor_cfg, anchor_memory,
                                                 anchor_move, anchor_read, audit.emit, move_both=anchor_move_both)

            def verify_anchor_scene(expected, allow_reselect=False, deadline=None):
                votes.reset(ros_now())
                end = time.monotonic()+spec['verify_timeout']
                if deadline is not None:
                    end = min(end, deadline)
                while True:
                    guard(require_monitor=False)
                    observations()
                    current = snapshot()
                    selected_skill = scene_label(current) if unified else recovery_trigger(current,spec['recovery_hits'])
                    if (unified and selected_skill is not None) or (not unified and ((current.get('last') and current['last']['skill'] not in ('multi','right') and stable_monitor_vote(current, spec['normal_hits'], spec['recovery_hits'])) or selected_skill in ('multi','right'))):
                        selected_skill = selected_skill or current['last']['skill']
                        if selected_skill != expected and not allow_reselect:
                            raise RuntimeError('Scene changed during anchor transition; requested skill no longer valid')
                        return selected_skill
                    if time.monotonic() > end:
                        raise TimeoutError('No stable post-anchor scene')
                    stop.wait(.05)

        if entry_mode in ('bag_initial','visual_precontact','approach_center','current'):
            anchor_transition = None

        # Do not initialize/reset the robot until all inference services are ready and seeing fresh frames.
        if phase_gate is None:
            while not stop.is_set():
                initial = snapshot()
                required = spec['normal_hits'] if initial['last'] and initial['last']['skill'] == 'normal' else spec['recovery_hits']
                if (scene_label(initial) is not None if unified else initial['fresh'] and initial['streak'] >= required):
                    break
                guard(require_monitor=False)
                if time.monotonic() > deadline:
                    raise TimeoutError('No stable fresh VLM scene after startup')
                stop.wait(.05)
        if stop.is_set():
            return
        guard()
        while paused.is_set():
            guard()
            stop.wait(.05)
        env.reset()  # Same initial external-control/head/gripper initialization as real_single_test.
        observations()
        active, recoveries, steps, normal_steps, release_since = 'normal', 0, 0, 0, None
        started = phase_start = time.monotonic()
        last_action = None
        recovery_cycle = None
        votes.reset(ros_now())
        if phase_gate is None:
            # Re-evaluate AFTER initialization, which can change the scene/gripper state.
            while True:
                s = guard()
                required = spec['normal_hits'] if s['last'] and s['last']['skill'] == 'normal' else spec['recovery_hits']
                if (scene_label(s) is not None if unified else s['fresh'] and s['streak'] >= required):
                    break
                if time.monotonic() - started > spec['verify_timeout']:
                    raise TimeoutError('No stable scene after environment initialization')
                stop.wait(.05)
        else:
            still()  # Record stable initial arm poses before the first Normal command.
            audit.emit('state', state='WAITING_FOR_A2', cycle=phase_gate.cycle)
        transition_config=spec.get('transition_safety',{'enabled':False})
        from kuavo_deploy.utils.transition_safety import MultiOpenGate,scene_after_boundary,no_grasp_decision
        multi_gate=MultiOpenGate(transition_config.get('multi_open_stable_seconds',.5),
                                spec.get('release_threshold',.15),spec['max_observation_age'])
        first_recovery_action=None
        last_deferred=False
        last_handover_gate_log=0.

        def update_multi_gate():
            # The controller may block on VLA inference; callbacks keep collecting real hand feedback.
            with env.obs_buffer._progress_lock:
                buf=env.obs_buffer.obs_buffer_data['gripper']
                history=[(float(t),list(values)) for t,values in zip(buf['timestamp'],buf['data'])]
            if not history:raise RuntimeError('Missing gripper history for multi authorization')
            stamp,hands=history[-1]
            validate_stamp(stamp,ros_now,spec['max_observation_age'],'multi_gate:gripper')
            state=[0.]*16
            state[7],state[15]=hands
            multi_gate.observe(stamp,state,last_action,feedback_history=history)
            return hands

        def checked_trigger(scene):
            if unified:
                label=scene_label(scene)
                return label if label in recovery_labels else None
            if spec.get('multi_confirmation',{}).get('enabled'):
                from kuavo_deploy.utils.multi_confirmation import candidate as multi_candidate
                if multi_candidate(scene):return 'multi'  # Stop first; NOT permission to enter Recovery.
            candidate=recovery_trigger(scene,spec['recovery_hits'])
            if spec.get('multi_confirmation',{}).get('enabled') and candidate=='multi':
                return None  # No legacy four-way-only fallback around dual-evidence decision.
            if transition_config.get('enabled') and candidate=='multi':
                return recovery_trigger(multi_gate.filter(scene),spec['recovery_hits'])
            return candidate

        def check_stopped_scene(phase):
            boundary=ros_now()
            votes.reset(boundary)
            audit.emit('state',state='VERIFY_TRANSITION_SCENE',phase=phase,not_before_ros=boundary)
            end=time.monotonic()+transition_config['scene_timeout']
            while True:
                current=guard(require_monitor=False)
                observations()
                if time.monotonic()>end:raise TimeoutError('No fresh stable stopped transition scene: '+phase)
                label=scene_label(current,boundary) if unified else scene_after_boundary(current,boundary,spec['normal_hits'],spec['recovery_hits'])
                if label in spec['expected_servers']:
                    audit.emit('transition_scene_confirmed',phase=phase,label=label,evidence=current)
                    return label,current
                if time.monotonic()>end:raise TimeoutError('No fresh stable stopped transition scene: '+phase)
                stop.wait(.05)

        def cancel_attempt(skill,reason,scene,next_skill='normal'):
            nonlocal active,last_action,recovery_cycle,transition_holding,pending_switch,resume_check,withdrawal_deadline,first_recovery_action
            clients.reset(skill)
            clients.reset('normal')
            if anchor_memory is not None:anchor_memory.clear('recovery_cancelled')
            active,last_action,recovery_cycle='normal',None,None
            pending_switch=next_skill if next_skill!='normal' else None
            resume_check=withdrawal_deadline=first_recovery_action=None
            votes.reset(ros_now())
            transition_holding=False
            audit.emit('state',state='RECOVERY_CANCELLED',requested_skill=skill,reason=reason,
                       next_skill=next_skill,success=False,evidence=scene)

        audit.emit('state', state='NORMAL', checkpoint=spec['expected_servers']['normal']['checkpoint'])
        while not stop.is_set():
            if time.monotonic() - started > spec['demo_timeout']:
                raise TimeoutError('Demo duration limit reached')
            s = guard()
            if unified and active=='normal' and pending_switch is None and scene_label(s) is None:
                transition_holding=True
                clients.reset('normal')
                label,current=check_stopped_scene('await_valid_scene')
                pending_switch=label if label in recovery_labels else None
                transition_holding=False
                continue
            if paused.is_set():
                clients.reset(active)
                if anchor_memory is not None:
                    anchor_memory.clear('operator_pause')
                audit.emit('state', state='OPERATOR_PAUSED', active_skill=active)
                operator_pause_started=time.monotonic()
                while paused.is_set() and not stop.is_set():
                    guard()
                    stop.wait(.05)
                if first_recovery_action is not None:first_recovery_action+=time.monotonic()-operator_pause_started
                operator_pause_started=None
                votes.reset(ros_now())
                continue
            if active=='normal' and transition_config.get('enabled'):
                hands=update_multi_gate()
                deferred=recovery_trigger(s,spec['recovery_hits'])=='multi' and checked_trigger(s) is None
                if deferred and not last_deferred:audit.emit('multi_switch_deferred',reason='Wait for open hands and post-release source frames; Normal remains active',
                    measured_hands=hands,command_hands=None if last_action is None else [float(last_action[7]),float(last_action[15])],gate=multi_gate.status(s))
                last_deferred=deferred
            if active == 'normal' and (pending_switch is not None or
                    checked_trigger(s) in recovery_labels):
                selected=pending_switch or checked_trigger(s)
                transition_holding = True
                source_ros = ros_now()
                trigger_cutoff = source_ros  # Exclude artificial settling, retain the latest real stationary point.
                audit.emit('state', state='STOPPING_NORMAL', trigger=s, pending_skill=pending_switch,
                           history_cutoff=trigger_cutoff)
                pending_switch = None
                clients.reset('normal')  # Synchronous actor has no local action queue or in-flight request here.
                still()
                if unified:
                    selected,current=check_stopped_scene('failure_entry')
                    if selected=='normal':
                        clients.reset('normal');last_action=None;votes.reset(ros_now())
                        transition_holding=False
                        audit.emit('state',state='RECOVERY_CANCELLED',reason='No confirmed failure after stopping',next_skill='normal',success=False)
                        continue
                    audit.emit('failure_request_latched',requested_skill=selected,evidence=current,rule='2_of_3')
                if not unified and selected=='multi' and spec.get('multi_confirmation',{}).get('enabled'):
                    from kuavo_deploy.utils.multi_confirmation import decide as confirm_multi
                    boundary=ros_now()
                    votes.reset(boundary)
                    audit.emit('state',state='VERIFY_MULTI_STOPPED',not_before_ros=boundary)
                    deadline=time.monotonic()+transition_config['scene_timeout']
                    while True:
                        current=guard(require_monitor=False)
                        observations()
                        hands=update_multi_gate()
                        if time.monotonic()>deadline:
                            raise TimeoutError('Stopped multi scene unresolved; no Normal or Recovery actions submitted')
                        # Cancelling a false alarm must not require releasing a held parcel.
                        decision=confirm_multi(current,boundary,spec['max_vote_gap_seconds'])
                        if decision=='multi':
                            decision=confirm_multi(multi_gate.filter(current),boundary,spec['max_vote_gap_seconds'])
                        if decision is not None:break
                        stop.wait(.05)
                    if decision=='normal':
                        clients.reset('normal');last_action=None;votes.reset(ros_now())
                        transition_holding=False
                        audit.emit('state',state='MULTI_CANDIDATE_REJECTED',reason='Three valid stopped frames do not confirm multi; resume Normal')
                        continue
                    if decision=='multi':
                        audit.emit('multi_request_latched',evidence=current,not_before_ros=boundary)
                    else:
                        audit.emit('multi_candidate_reclassified',requested_skill=decision,evidence=current,
                                   reason='Three fresh stopped frames agree another failure; use its existing entry checks')
                    selected=decision
                audit.emit('entry_precheck_skipped',requested_skill=selected,reason='Confirmed vote locks Recovery through entry')
                if recoveries >= spec['max_recoveries']:
                    raise RuntimeError('Recovery attempt limit reached')
                def prepare_recovery_entry(skill):
                    nonlocal last_action
                    from kuavo_deploy.utils.recovery_release import open_before_recovery
                    def release_check():
                        guard(require_monitor=False)
                        if paused.is_set():raise InterruptedError('Paused during pre-Recovery release')
                    def release_feedback():
                        _,state=anchor_read() if anchor_cfg['enabled'] else observations()
                        with env.obs_buffer._progress_lock:
                            buf=env.obs_buffer.obs_buffer_data['gripper']
                            stamp=float(buf['timestamp'][-1]);hands=list(buf['data'][-1])
                        validate_stamp(stamp,ros_now,spec['max_observation_age'],'pre_recovery_release:gripper')
                        state=list(state);state[7],state[15]=hands
                        return stamp,state
                    if skill=='fallen' and spec.get('handover_entry_release',{}).get('enabled'):
                        def open_right():
                            # Use the SDK right-only path, including qiangnao_touch routing.
                            # No left EEF reset and no arm command during release.
                            release_check()
                            env.qiangnao.control_right(target_positions=[0,100,0,0,0,0])
                            audit.emit('right_hand_release_command',requested_skill=skill,target_positions=[0,100,0,0,0,0])
                        opened=open_before_recovery(spec['handover_entry_release'],release_feedback,
                            open_right,release_check,stop.wait,time.monotonic,audit.emit,skill,hand_indices=(15,))
                        if opened:
                            last_action=None
                            still()
                    if entry_mode=='current':
                        _,entry_state=anchor_read() if anchor_cfg['enabled'] else observations()
                        if skill=='fallen' and spec.get('handover_entry_release',{}).get('enabled'):
                            from kuavo_deploy.utils.handover_entry import check_entry_grippers
                            check_entry_grippers(entry_state,anchor_cfg['open_threshold'])
                        audit.emit('entry_interpolation_skipped',requested_skill=skill,reason='Configured current-pose entry; no arm prepositioning')
                        audit.emit('state',state='CURRENT_POSE_READY',requested_skill=skill,measured_state=list(map(float,entry_state)))
                        audit.emit('eef_preserved_on_switch',requested_skill=skill,measured_hands=[float(entry_state[7]),float(entry_state[15])])
                        return skill
                    entry_gripper_check=None
                    entry_move_both=anchor_move_both if anchor_cfg['enabled'] else None
                    if spec.get('preserve_eef_on_switch'):
                        _,entry_state=anchor_read()
                        audit.emit('eef_preserved_on_switch',requested_skill=skill,measured_hands=[float(entry_state[7]),float(entry_state[15])])
                        if abs(entry_state[15])>anchor_cfg['open_threshold']:
                            if spec.get('handover_entry_release',{}).get('enabled'):
                                raise RuntimeError('Right hand closed again after entry release; refusing Recovery')
                            if spec.get('closed_hand_entry')!='current':raise RuntimeError('Closed hands: preserve EEF refuses entry interpolation')
                            audit.emit('entry_interpolation_skipped',requested_skill=skill,reason='Preserve closed right EEF; Recovery starts from current measured pose')
                            return skill
                        from kuavo_deploy.utils.handover_entry import check_entry_grippers
                        entry_gripper_check=lambda state:check_entry_grippers(state,anchor_cfg['open_threshold'])
                        entry_gripper_check(entry_state)
                        entry_move_both=lambda target:anchor_move_both(target,gripper_check=entry_gripper_check)
                        audit.emit('entry_gripper_policy',requested_skill=skill,required_open_hand='right',
                                   left_closure_blocks_entry=False,measured_hands=[float(entry_state[7]),float(entry_state[15])])
                    opened=open_before_recovery(spec.get('pre_recovery_release',{}),release_feedback,
                                                lambda:env._control_eef(0.,0.),release_check,
                                                stop.wait,time.monotonic,audit.emit,skill)
                    if opened:
                        last_action=None
                        still()
                    if entry_mode == 'approach_center':
                        from kuavo_deploy.utils.bag_initial_entry import enter
                        enter(skill,initial_references[skill],anchor_cfg,anchor_read,anchor_move,audit.emit,
                              move_both=entry_move_both,state_prefix='APPROACH_CENTER',gripper_check=entry_gripper_check)
                        still()
                        return skill
                    if entry_mode == 'visual_precontact':
                        from kuavo_deploy.utils.precontact_entry import select_live
                        from kuavo_deploy.utils.bag_initial_entry import enter
                        def entry_image():
                            from PIL import Image
                            with env.obs_buffer._progress_lock:
                                buf=env.obs_buffer.obs_buffer_data['head_cam_h']
                                stamp=float(buf['timestamp'][-1])
                                data=buf['data'][-1].detach().cpu().numpy().copy()
                            validate_stamp(stamp,ros_now,spec['max_observation_age'],'visual_entry:head')
                            rgb=np.clip(data.squeeze(0).transpose(1,2,0)*255,0,255).astype(np.uint8)
                            return Image.fromarray(rgb),stamp
                        reference=select_live(skill,spec['precontact_entry'],qwen_client,entry_image,
                            release_check,stop.wait,time.monotonic,ros_now,audit,
                            cfg.env.limits['joint_q']['min'],cfg.env.limits['joint_q']['max'],
                            read_state=lambda:anchor_read()[1],motion_config=anchor_cfg)
                        enter(skill,reference,anchor_cfg,anchor_read,anchor_move,audit.emit,move_both=entry_move_both,
                              state_prefix='VISUAL_ENTRY' if skill=='fallen' else 'BAG_INITIAL',gripper_check=entry_gripper_check)
                        still()
                        return skill
                    if entry_mode == 'bag_initial':
                        from kuavo_deploy.utils.bag_initial_entry import enter
                        enter(skill, initial_references[skill], anchor_cfg, anchor_read, anchor_move, audit.emit,
                              move_both=entry_move_both,gripper_check=entry_gripper_check)
                        still()
                        return skill

                    if entry_cfg['enabled'] and spec['recovery_skills'][skill]['use_right_arm_entry']:
                        right_arm_entry()
                    if anchor_transition is not None:
                        observations()
                        # Never select artificial stopping or entry motion as Normal history.
                        anchor_transition.enter(skill, ros_now(), cutoff=trigger_cutoff)
                        still()
                        anchor_transition.assert_pose(anchor_transition.resume_state)
                        return skill
                    return skill

                audit.emit('recovery_entry_locked',requested_skill=selected)
                prepare_recovery_entry(selected)
                if selected == 'multi' and spec.get('multi_return_to_entry', False):
                    _, entry_state = anchor_read()
                    multi_entry_target = list(entry_state[:7]) + list(entry_state[8:15])
                    audit.emit('multi_entry_pose_saved', target=multi_entry_target, source='measured_after_entry')
                audit.emit('entry_postcheck_skipped',requested_skill=selected,reason='Execute locked Recovery after entry; monitor continues recording')
                if anchor_memory is not None:
                    anchor_memory.clear('skill_switch')
                    resume_check = None
                clients.reset(selected)
                active, phase_start, release_since, last_action = selected, time.monotonic(), None, None
                policy_handoff=None
                if selected=='fallen' and spec.get('recovery_policy_handoff',{}).get('enabled'):
                    from kuavo_deploy.utils.policy_handoff import PolicyHandoff
                    _,handoff_state=anchor_read()
                    policy_handoff=PolicyHandoff(handoff_state,spec['recovery_policy_handoff'],time.monotonic(),
                        previous_command=getattr(env,'last_safety_sent_arm_command',None))
                    audit.emit('recovery_policy_handoff_started',state=list(map(float,handoff_state)),
                               seed_action=policy_handoff.previous.tolist(),config=spec['recovery_policy_handoff'],
                               source=policy_handoff.command_source)
                recoveries += 1
                if selected=='fallen' and spec.get('held_required_grasps',1)>1:
                    from kuavo_deploy.utils.handover_completion import RegraspCycle
                    recovery_cycle=RegraspCycle(spec)
                else:
                    recovery_cycle = RecoveryGripperCycle(spec)
                first_recovery_action=None
                from kuavo_deploy.utils.multi_completion import WithdrawalDeadline
                withdrawal_deadline = WithdrawalDeadline(spec.get('multi_exit_delay_seconds',3.)) if selected == 'multi' else None
                withdrawal_source = 'timed_grace' if selected == 'multi' else 'model'
                votes.reset(ros_now())
                transition_holding = False
                audit.emit('state', state='RECOVERING', active_skill=active, arm=spec['recovery_skills'][active]['arm'],
                           attempt=recoveries, checkpoint=spec['expected_servers'][active]['checkpoint'])
                log.info('Executing Recovery; completion requires gripper closure/release and scene verification; timeout=%.0fs', spec['recovery_timeout'])
                continue
            if active in recovery_labels and time.monotonic() - phase_start > spec['recovery_timeout']:
                raise TimeoutError(f'Recovery did not complete before timeout; gripper_stage={recovery_cycle.stage}')
            if active in recovery_labels and transition_config.get('enabled') and first_recovery_action is not None:
                _,raw=anchor_read()
                decision=no_grasp_decision(recovery_cycle,time.monotonic()-first_recovery_action,raw,last_action,s,
                    transition_config,spec['normal_hits'],spec['recovery_hits'])
                if unified and recovery_cycle.stage=='waiting_for_grasp' and not recovery_cycle.completed_cycles:
                    elapsed=time.monotonic()-first_recovery_action
                    if elapsed<transition_config['no_grasp_timeout_seconds']:
                        open_hands=last_action is not None and all(abs(raw[i])<=.15 and last_action[i]<=.15 for i in (7,15))
                        label=scene_label(s)
                        decision=label if elapsed>=transition_config['cancel_no_target_after_seconds'] and open_hands and label!=active else None
                if decision=='stop':raise TimeoutError('Recovery made no effective grasp within no-grasp action timeout')
                if decision is not None and decision!=active:
                    transition_holding=True
                    clients.reset(active)
                    still()
                    label,current=check_stopped_scene('no_grasp_recheck')
                    _,raw=anchor_read()
                    if any(abs(raw[i])>spec.get('release_threshold',.15) for i in (7,15)):
                        raise RuntimeError('Hands not open during no-grasp cancellation')
                    if label!=active:
                        cancel_attempt(active,'No effective grasp and recovery scene changed',current,label)
                        continue
                    transition_holding=False
            obs, state = observations()
            if phase_gate is not None and phase_gate.pending and active == 'normal':
                continue  # Wait for fresh post-A2 classification before another policy command.
            if active in recovery_labels:
                hand_index = recovery_arm_index(spec, active)
                previous_stage = recovery_cycle.stage
                stage = recovery_cycle.update(float(last_action[hand_index]) if last_action is not None else None,
                                              float(state[hand_index]), float(obs['_progress_monitor_observation']['state_timestamps']['gripper']))
                if stage != previous_stage:
                    audit.emit('recovery_gripper_stage', active_skill=active, arm=spec['recovery_skills'][active]['arm'],
                               stage=stage, command_gripper=float(last_action[hand_index]) if last_action is not None else None,
                               measured_gripper=float(state[hand_index]), completed_cycles=recovery_cycle.completed_cycles,confirmed_grasps=getattr(recovery_cycle,'confirmed_grasps',None))
                    log.info('Recovery gripper stage: %s', stage)
                    votes.reset(ros_now())  # Completion needs normal frames captured AFTER the release.
                    s = snapshot()
            if active=='fallen' and spec.get('held_terminal_pose') and time.monotonic()-last_handover_gate_log>=1.:
                from kuavo_deploy.utils.handover_completion import terminal_evidence,visual_ready
                audit.emit('handover_exit_gate',confirmed_grasps=getattr(recovery_cycle,'confirmed_grasps',0),
                           required_grasps=spec.get('held_required_grasps',1),completed_cycles=recovery_cycle.completed_cycles,
                           holding_valid=getattr(recovery_cycle,'holding_valid',False),
                           terminal=terminal_evidence(state,spec['held_terminal_pose']),
                           handover_visual_confirmed=visual_ready(s),normal_confirmed=bool(s['fresh'] and s['last']['skill']=='normal' and s['streak']>=spec['normal_hits']))
                last_handover_gate_log=time.monotonic()
            multi_ready = True
            if active == 'multi':
                from kuavo_deploy.utils.multi_completion import normal_two_of_three
                normal_vote = True if unified else normal_two_of_three(s)
                previous_since=withdrawal_deadline.since
                multi_ready=withdrawal_deadline.due(time.monotonic(),
                    recovery_cycle.stage=='released' and recovery_cycle.completed_cycles>=1,
                    True if unified else s['fresh'],normal_vote)
                if previous_since is None and withdrawal_deadline.since is not None:
                    audit.emit('multi_exit_grace_started',seconds=withdrawal_deadline.seconds,rule='release_then_fixed_grace' if unified else 'normal_2_of_3_latched',evidence=s)
                if multi_ready:
                    audit.emit('multi_exit_grace_elapsed',seconds=withdrawal_deadline.seconds,
                               completion_source='timed_grace')
            from kuavo_deploy.utils.skill_demo import recovery_motion_complete
            stop_recovery = (active in recovery_labels and
                ((active=='multi' and multi_ready and time.monotonic()-phase_start>=spec['minimum_recovery_seconds']
                  and recovery_motion_complete(recovery_cycle,float(state[hand_index]),s,active,spec,state))
                 or (active!='multi' and recovery_motion_complete(recovery_cycle,float(state[hand_index]),s,active,spec,state))))
            if stop_recovery:
                transition_holding = True
                audit.emit('state', state='VERIFY_RECOVERY', active_skill=active, evidence=s, measured_gripper=float(state[hand_index]),
                           completion_source=withdrawal_source if active=='multi' else 'model')
                audit.emit('recovery_motion_latched',active_skill=active,completed_cycles=recovery_cycle.completed_cycles,
                           reason='No new policy actions during post-stop verification')
                log.info('Recovery actions stopping; post-stop scene verification timeout=%.0fs', spec['verify_timeout'])
                clients.reset(active)
                still()
                direct_handover=(active=='fallen' and handover_resume_reference is not None)
                if direct_handover:audit.emit('handover_completion_latched',evidence=s,confirmed_grasps=getattr(recovery_cycle,'confirmed_grasps',0))
                if not direct_handover and (unified or active!='multi'):votes.reset(ros_now())  # Multi already has a locked completion vote.
                verify_end = time.monotonic() + spec['verify_timeout']
                exit_boundary=ros_now() if unified else None
                resolved_scene=None
                while not direct_handover and (unified or active!='multi'):
                    s = guard(require_monitor=False)  # Hold while bounded visual verification waits.
                    verify_obs, measured = observations()
                    previous_stage = recovery_cycle.stage
                    recovery_cycle.update(float(last_action[hand_index]), float(measured[hand_index]),
                                          float(verify_obs['_progress_monitor_observation']['state_timestamps']['gripper']))
                    if recovery_cycle.stage != previous_stage:
                        votes.reset(ros_now())
                        s = snapshot()
                    resolved_scene=scene_label(s,exit_boundary) if unified else None
                    if unified:
                        motion_done=recovery_motion_complete(recovery_cycle,float(measured[hand_index]),s,active,spec,measured)
                        if motion_done and resolved_scene is not None and time.monotonic()-phase_start>=spec['minimum_recovery_seconds']:break
                    elif (time.monotonic()-phase_start>=spec['minimum_recovery_seconds']
                            and recovery_exit_ready(recovery_cycle,float(measured[hand_index]),s,active,spec,measured)):
                        break
                    if time.monotonic() > verify_end:
                        raise TimeoutError('Recovery post-stop scene/release verification failed')
                    stop.wait(.05)
                finished_skill = active
                next_skill = resolved_scene if unified else ('normal' if active=='multi' else s['last']['skill'])
                if unified:
                    from kuavo_deploy.utils.failure_policy import finish_attempt
                    finish_attempt(finished_skill,next_skill,same_failure_retries,spec['failure_policy'].get('same_failure_retries',1))
                    audit.emit('completed_recovery_scene',finished_skill=finished_skill,next_skill=next_skill,
                               retries=same_failure_retries.get(finished_skill,0),rule='2_of_3')
                if finished_skill=='fallen' and spec.get('held_exit_evidence')=='any':
                    next_skill='normal'  # Qualified terminal region OR dedicated visual readiness owns completion.
                pending_switch = next_skill if next_skill != 'normal' else None
                if finished_skill=='fallen' and handover_resume_reference is not None:
                    audit.emit('state',state='HANDOVER_TO_NORMAL_PREPOSITIONING',reference=handover_resume_reference)
                    anchor_move_both(handover_resume_reference['target'],held=True)
                    still()
                    audit.emit('state',state='HANDOVER_NORMAL_READY',target=handover_resume_reference['target'])
                if finished_skill == 'multi' and spec.get('multi_normal_handoff_reference') and (not unified or next_skill=='normal'):
                    if multi_exit_reference is None:raise RuntimeError('Missing multi Normal handoff reference')
                    audit.emit('state',state='MULTI_RETURN_TO_NORMAL_APPROACH',reference=multi_exit_reference)
                    anchor_move_both(multi_exit_reference['target'])
                    still()
                    audit.emit('state',state='MULTI_NORMAL_APPROACH_READY',target=multi_exit_reference['target'])
                if finished_skill == 'multi' and spec.get('multi_return_to_bag_last',False) and (not unified or next_skill=='normal'):
                    if multi_exit_reference is None:raise RuntimeError('Missing multi exit bag reference')
                    audit.emit('state',state='MULTI_RETURN_TO_BAG_LAST',reference=multi_exit_reference)
                    anchor_move_both(multi_exit_reference['target'])
                    still()
                    audit.emit('state',state='MULTI_BAG_LAST_RETURNED',target=multi_exit_reference['target'])
                if finished_skill == 'multi' and spec.get('multi_return_to_entry', False) and (not unified or next_skill=='normal'):
                    if multi_entry_target is None:
                        raise RuntimeError('Missing measured multi entry pose; refusing Normal resume')
                    audit.emit('state', state='MULTI_RETURN_TO_ENTRY', target=multi_entry_target)
                    anchor_move_both(multi_entry_target)
                    still()
                    audit.emit('state', state='MULTI_ENTRY_RETURNED', target=multi_entry_target)
                if anchor_transition is not None and finished_skill in ('front', 'right') and (not unified or next_skill=='normal'):
                    expected_processes = anchor_transition.leave(finished_skill)
                    still()
                    next_skill = verify_anchor_scene('normal', allow_reselect=True)
                    pending_switch = next_skill if next_skill != 'normal' else None
                    anchor_transition.assert_pose(anchor_transition.resume_state)
                    resume_check = None
                    if next_skill == 'normal':
                        resume_check = dict(expected=expected_processes, hits=0,
                                            deadline=time.monotonic()+anchor_cfg['resume_timeout'])
                        audit.emit('state', state='VERIFY_NORMAL_CONTINUATION', expected_processes=expected_processes)
                if entry_mode in ('bag_initial','visual_precontact','approach_center','current') and anchor_memory is not None:
                    anchor_memory.clear('bag_initial_exit')
                clients.reset('normal')
                if progress_gate is not None and finished_skill == 'fallen' and next_skill == 'normal':
                    progress_gate.after_recovery()
                    progress_current = None
                    progress_wait_started = None
                    audit.emit('progress_forced_resume', phase='P2', reason='verified_recovery_exit', old_action_cache_cleared=True)
                if anchor_memory is not None and finished_skill not in ('front', 'right'):
                    anchor_memory.clear('recovery_exit_without_anchor_return')
                active, release_since, last_action = 'normal', None, None
                recovery_cycle = None
                votes.reset(ros_now())
                transition_holding = False
                audit.emit('state', state='RECOVERY_HANDOFF_PENDING' if pending_switch else 'NORMAL_RESUMED',
                           finished_skill=finished_skill, requested_skill=next_skill, recoveries=recoveries,
                           completion_source=withdrawal_source if finished_skill=='multi' else 'model')
                continue
            if active == 'normal' and progress_gate is not None:
                timing = obs.get('_progress_monitor_observation') or {}
                cameras = timing.get('camera_timestamps') or {}
                head_stamp = cameras.get('observation.images.head_cam_h')
                if head_stamp is None or len(cameras) < 3:
                    raise RuntimeError('Progress monitor requires timestamps for all three cameras')
                monitor_started = time.monotonic()
                probabilities = progress_monitor.predict(obs)
                age = ros_now() - min(map(float, cameras.values()))
                if not -0.05 <= age <= spec['max_observation_age']:
                    raise RuntimeError('Progress observation became stale before policy inference')
                selected_phase = progress_gate.observe(probabilities, float(head_stamp))
                audit.emit('progress_prediction', probabilities=probabilities, selected_phase=selected_phase,
                           phase=progress_gate.phase, observation_id=timing.get('observation_id'),
                           camera_timestamps=cameras, frame_age_seconds=age,
                           inference_seconds=time.monotonic()-monitor_started)
                if selected_phase is None:
                    if progress_wait_started is None:
                        # Do not resume a chunk inferred before an uncertain or
                        # changing phase after the gate becomes stable again.
                        clients.reset('normal')
                        progress_wait_started = time.monotonic()
                        audit.emit('progress_waiting', reason='uncertain_or_transition', old_action_cache_cleared=True)
                    if time.monotonic() - progress_wait_started > progress_cfg['prediction_timeout_seconds']:
                        raise TimeoutError('No stable, fresh progress phase; no further actions sent')
                    stop.wait(.05)
                    continue
                progress_wait_started = None
                progress_current = set_progress_condition(
                    clients, spec['normal_instruction'], selected_phase, progress_current, audit.emit)
            t = time.monotonic()
            inference_serial = monitor_resume_serial
            if anchor_memory is not None and active == 'normal':
                timing = obs.get('_progress_monitor_observation')
                if not timing or not timing.get('observation_id'):
                    raise RuntimeError('Normal observation lacks bound Progress Monitor timestamps')
                anchor_memory.request(timing['observation_id'],
                    timing['state_timestamps']['joint_q'], state.tolist(), time.time())
            action = clients.action(active, obs).detach().cpu().numpy().reshape(-1)
            if resume_check is not None and active == 'normal' and resume_check['hits'] == 0:
                # First resumed prefix must match an allowed process before any proposed action is sent.
                deadline_progress = time.monotonic() + anchor_cfg['max_progress_age']
                while True:
                    guard()
                    observations()
                    bound = anchor_memory.latest
                    if bound and bound['observation_id'] == timing['observation_id']:
                        if bound['process'] not in resume_check['expected']:
                            raise RuntimeError('First Normal continuation prefix does not match expected process')
                        break
                    if time.monotonic() > deadline_progress:
                        raise TimeoutError('No fresh bound progress for first resumed Normal action')
                    stop.wait(.02)
            # An inference call can be slow. Recheck trigger, images, stop and pause BEFORE submitting it.
            latest = guard()
            _, submission_state = observations()
            if phase_gate is not None and phase_gate.pending:
                latest = guard()
            else:
                latest = snapshot()
            if inference_serial != monitor_resume_serial:
                audit.emit('action_discarded', reason='Monitor paused/resumed during inference; cached action cleared')
                continue
            if paused.is_set() or stop.is_set():
                continue
            if active=='normal' and transition_config.get('enabled'):
                update_multi_gate()
            if active == 'normal' and checked_trigger(latest) in recovery_labels:
                audit.emit('normal_action_discarded', reason='Recovery trigger arrived during inference')
                continue
            if resume_check is not None and active == 'normal':
                if resume_check['hits'] >= anchor_cfg['resume_hits']:
                    audit.emit('normal_continuation_confirmed', expected=resume_check['expected'], hits=resume_check['hits'])
                    resume_check = None
                elif time.monotonic() > resume_check['deadline']:
                    raise TimeoutError('Normal continuation not confirmed by distinct progress observations')
            if action.shape != (16,) or not np.all(np.isfinite(action)):
                raise ValueError('Policy returned an invalid action')
            if active=='fallen' and policy_handoff is not None and not policy_handoff.done:
                raw_action=action.copy()
                action,handoff_status=policy_handoff.apply(raw_action,time.monotonic())
                audit.emit('recovery_policy_handoff_action',raw_action=raw_action.tolist(),
                           sent_action=action.tolist(),**handoff_status)
            if active=='multi' and withdrawal_deadline.since is not None:
                action=action.copy()
                action[7]=action[15]=0.  # No new grasp once successful exit is latched.
            audit.emit('action_submission', active_skill=active, action=action.tolist())
            _, _, terminated, truncated, _ = env.step(action)  # Existing control + SafetySupervisor unchanged.
            last_action = action
            if active in recovery_labels and first_recovery_action is None:first_recovery_action=time.monotonic()
            if anchor_memory is not None and active == 'normal':
                post_obs, post_state = observations()
                post_stamp = post_obs['_progress_monitor_observation']['state_timestamps']['joint_q']
                anchor_memory.executed(post_stamp, post_state.tolist(), action.tolist(), time.time())
            last_action = action
            steps += 1
            normal_steps += active == 'normal'
            log.info('Step %d time: %.3fs skill=%s', steps, time.monotonic() - t, active)
            if terminated or truncated or (active == 'normal' and normal_steps >= cfg.inference.max_episode_steps):
                audit.emit('state', state='DEMO_STEP_LIMIT_OR_ENV_DONE', steps=steps, normal_steps=normal_steps)
                break
    except InterruptedError as exc:
        audit.emit('stopped', reason=str(exc))
    except BaseException as exc:
        audit.emit('fault', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop.set()
        reader_stop.set()
        if reader is not None:
            reader.join(timeout=2)
        # No more env.step calls; terminating only owned servers also destroys their cached chunks.
        if clients is not None:
            if service_lease is not None:
                for skill in spec['expected_servers']:
                    try:
                        clients.reset(skill)
                    except Exception as exc:
                        audit.emit('service_reset_failed', skill=skill, error=str(exc))
            clients.close()
        if service_lease is not None:
            service_lease.close()
        children.close()
        if arm is not None:
            arm.env.close()
        audit.emit('finished', robot_actions_no_longer_submitted=True)
        audit.file.close()
        if timing_env_before is None:
            os.environ.pop('KUAVO_PROGRESS_MONITOR_TIMESTAMPS', None)
        else:
            os.environ['KUAVO_PROGRESS_MONITOR_TIMESTAMPS'] = timing_env_before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--demo-config', type=Path, help='Overrides deployment YAML skill_demo_config')
    parser.add_argument('--recovery-entry-mode', choices=['anchor', 'bag_initial', 'visual_precontact', 'approach_center', 'current'],
                        help='Override entry mode: anchor, bag_initial, visual_precontact, fixed approach_center, or current measured pose')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    import yaml
    deployment=yaml.safe_load(args.config.read_text())
    spec = load_demo(args.demo_config or deployment.get('skill_demo_config','configs/deploy/lingbot_skill_demo.yaml'))
    if args.recovery_entry_mode:
        spec['recovery_entry_mode'] = args.recovery_entry_mode
        from kuavo_deploy.utils.bag_initial_entry import validate_baseline
        validate_baseline(spec)
    validate_deployment(args.config)
    if args.preflight or not args.execute:
        history_enabled = spec['task_anchor']['enabled'] and spec['recovery_entry_mode']=='anchor'
        print(json.dumps(dict(mode='preflight_no_model_no_ros_no_motion', servers=spec['expected_servers'],
                              recovery_hits=spec['recovery_hits'], normal_hits=spec['normal_hits'],
                              output_labels=list(spec['expected_servers']),
                              recovery_arms={k: v['arm'] for k, v in spec['recovery_skills'].items()},
                              task_anchor=spec.get('task_anchor'), vlm_after_a2=spec.get('vlm_after_a2'),
                              anchor_mode=spec['recovery_entry_mode'],
                              handover_entry_release=spec.get('handover_entry_release',{'enabled':False}),
                              recovery_policy_handoff=spec.get('recovery_policy_handoff',{'enabled':False}),
                              progress_experiment=spec.get('progress_experiment', {'enabled': False}),
                              entry_candidate_banks=spec.get('precontact_entry',{}).get('banks',{}) if spec['recovery_entry_mode']=='visual_precontact' else {},
                              prompt=str(root_path(spec['vlm_prompt']))), indent=2))
        return
    execute(args.config.resolve(), spec)


if __name__ == '__main__':
    main()
