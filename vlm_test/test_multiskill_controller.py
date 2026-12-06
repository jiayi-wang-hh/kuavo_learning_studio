"""Execute the real controller against fake services/observations, never ROS or actuators."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch
import numpy as np

from kuavo_deploy.utils.skill_demo import load_demo, ROOT
from kuavo_deploy.src.scripts import script_skill_demo as runner


class ControllerFlowTests(unittest.TestCase):
    def test_monitor_records_before_a2_without_feeding_switch_votes(self):
        from unittest.mock import Mock
        for allowed in (False, True):
            with self.subTest(allowed=allowed), TemporaryDirectory() as directory:
                session = Path(directory)/'session'
                session.mkdir()
                row = {'event':'judgment', 'parsed':{'skill':'multi'}, 'accepted_current':True}
                (session/'events.jsonl').write_text(json.dumps(row)+'\n')
                stop = Mock()
                stop.wait.side_effect = [False, True]
                votes, audit = Mock(), Mock()
                reader = runner.MonitorReader(Path(directory), votes, lambda:100., stop, audit,
                                              voting_allowed=lambda:allowed)
                reader.run()
                self.assertIsNone(reader.error)
                self.assertEqual(votes.feed.call_count, int(allowed))
                self.assertEqual(audit.emit.call_args.kwargs['switching_authorized'], allowed)

    def test_handover_current_entry_never_prepositions_or_forces_release(self):
        self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,direct=True)

    def test_handover_visual_entry_arrives_before_recovery_actions_and_preserves_hands(self):
        self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,visual=True)

    def test_handover_visual_entry_opens_right_before_interpolation(self):
        self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,visual=True,closed_entry=True)

    def test_handover_nonconverging_policy_bridge_stops_without_gripper_close(self):
        self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,visual=True,bridge_timeout=True)

    def test_handover_failed_right_release_never_interpolates_or_starts_policy(self):
        self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,visual=True,
                      closed_entry=True,left_closed_entry=True,release_respond=False)

    def test_handover_current_contrast_opens_closed_right_without_arm_entry(self):
        self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,direct=True,closed_entry=True)

    def test_handover_closed_left_hand_still_prepositions_without_forced_release(self):
        for mode in ('center','visual'):
            with self.subTest(mode=mode):
                self.run_flow(anchors=True,baseline=True,recovery='fallen',handover=True,
                              left_closed_entry=True,**{mode:True})

    def test_handover_visual_ready_can_exit_outside_terminal_region(self):
        self.run_flow(anchors=True,baseline=True,center=True,recovery='fallen',handover=True,handover_visual=True)

    def test_handover_keeps_grasp_on_recovery_to_normal_switch(self):
        self.run_flow(anchors=True,baseline=True,center=True,recovery='fallen',handover=True)

    def test_handover_closed_right_opens_then_uses_fixed_entry(self):
        self.run_flow(anchors=True,baseline=True,center=True,recovery='fallen',handover=True,closed_entry=True)

    def test_multi_exit_latch_survives_failure_flicker_and_forbids_new_close(self):
        self.run_flow(anchors=True,baseline=True,center=True,handoff=True,exit_flicker=True)

    def test_guarded_multi_can_complete_and_handoff(self):
        self.run_flow(anchors=True,baseline=True,center=True,transition=True,handoff=True)

    def test_post_entry_changed_failure_keeps_locked_skill(self):
        self.run_flow(anchors=True,baseline=True,center=True,transition=True,recovery='front',reselect=True)

    def test_post_entry_normal_still_starts_locked_recovery(self):
        self.run_flow(anchors=True,baseline=True,center=True,transition=True,entry_normal=True,cancel_entry=True,recovery='front')

    def test_no_grasp_normal_scene_cancels_without_success(self):
        self.run_flow(anchors=True,baseline=True,center=True,transition=True,no_grasp=True,recovery='front')

    def test_multi_returns_to_early_normal_approach(self):
        self.run_flow(anchors=True,baseline=True,center=True,handoff=True)

    def test_approach_center_all_skills_without_visual_choice(self):
        for skill in ('front','multi','right'):
            with self.subTest(skill=skill):self.run_flow(anchors=True,baseline=True,center=True,recovery=skill,bag_last=(skill=='multi'))

    def test_multi_returns_to_configured_start_bag_last_command(self):
        self.run_flow(anchors=True,baseline=True,bag_last=True)

    def test_visual_precontact_entry_retains_multi_return(self):
        self.run_flow(anchors=True,baseline=True,visual=True)

    def test_front_to_multi_then_normal_after_grace(self):
        self.run_flow()

    def test_anchor_rollback_exit_alignment_and_normal_continuation(self):
        self.run_flow(anchors=True)

    def test_wrong_normal_restart_is_rejected_before_first_action(self):
        self.run_flow(anchors=True, bad_resume=True,recovery='right')

    def test_no_eligible_history_refuses_recovery_actions(self):
        self.run_flow(anchors=True, missing=True)

    def test_normal_after_entry_cannot_cancel_locked_recovery(self):
        for baseline in (False,True):
            for skill in ('front','multi','right'):
                with self.subTest(baseline=baseline,skill=skill):
                    self.run_flow(anchors=True,baseline=baseline,recovery=skill,entry_normal=True)

    def test_confirmed_failure_opens_closed_hands_before_baseline_motion(self):
        self.run_flow(anchors=True,baseline=True,auto_release=True)

    def test_multi_timed_exit_without_endpoint_or_assist(self):
        self.run_flow(anchors=True,baseline=True,early_normal=True,withdrawal=True,assist=True)

    def test_multi_waits_full_grace_even_if_endpoint_reached(self):
        self.run_flow(anchors=True,baseline=True,early_normal=True,withdrawal=True)

    def test_bag_baseline_all_skills_without_progress_monitor(self):
        for skill in ('front','multi','right'):
            with self.subTest(skill=skill):
                self.run_flow(anchors=True,baseline=True,recovery=skill,early_normal=True,gated=True)

    def test_front_uses_independent_history_and_returns_to_normal(self):
        self.run_flow(anchors=True,recovery='front')

    def test_right_uses_own_history_and_returns_to_normal(self):
        self.run_flow(anchors=True,recovery='right')

    def test_early_normal_does_not_end_recovery_before_gripper_cycle(self):
        self.run_flow(anchors=True,early_normal=True)

    def test_all_failure_labels_can_trigger_without_a2(self):
        for recovery in ('multi','right','front'):
            with self.subTest(recovery=recovery):
                self.run_flow(anchors=True,gated=True,recovery=recovery)

    def test_stopped_dual_confirmation_never_submits_normal_while_waiting(self):
        for mode in ['confirmed','cancel','cancel_closed','front','right','timeout']:
            with self.subTest(mode=mode):
                self.run_flow(anchors=True,baseline=True,transition=True,confirmation=mode)

    def test_released_front_right_stop_before_slow_visual_votes_and_never_reclose(self):
        for skill in ['front','right']:
            with self.subTest(skill=skill):
                self.run_flow(anchors=True,baseline=True,center=True,recovery=skill,release_wait=True)

    def test_unified_scene_policy_all_package_skills_and_multi_handoff_pose(self):
        for skill in ['front','multi','right']:
            with self.subTest(skill=skill):
                self.run_flow(anchors=True,baseline=True,center=True,handoff=True,transition=True,recovery=skill,unified=True)
        self.run_flow(anchors=True,baseline=True,center=True,handoff=True,transition=True,recovery='front',unified=True,reselect=True)

    def run_flow(self, anchors=False, bad_resume=False, missing=False, recovery='multi',early_normal=False,gated=False,baseline=False,withdrawal=False,auto_release=False,assist=False,entry_normal=False,visual=False,bag_last=False,center=False,handoff=False,transition=False,cancel_entry=False,no_grasp=False,reselect=False,exit_flicker=False,handover=False,closed_entry=False,handover_visual=False,direct=False,confirmation=None,release_wait=False,unified=False,left_closed_entry=False,release_respond=True,bridge_timeout=False):
        spec = load_demo(ROOT/('configs/deploy/lingbot_handover_demo.yaml' if handover else 'configs/deploy/lingbot_skill_demo.yaml'))
        spec['failure_policy']={'enabled':unified,'same_failure_retries':1}
        spec['multi_confirmation']['enabled']=bool(confirmation) or unified
        confirmation_boundary=[False]
        spec['output_root']='outputs/skill_demo'
        spec['transition_safety']['enabled']=transition
        spec['multi_return_to_entry'] = anchors and not bag_last and not handoff
        if not handoff:spec.pop('multi_normal_handoff_reference',None)
        spec['multi_return_to_bag_last'] = bag_last
        if not auto_release: spec['pre_recovery_release']={'enabled':False}
        spec['recovery_entry_mode'] = 'current' if direct else ('approach_center' if center else ('visual_precontact' if visual else ('bag_initial' if baseline else 'anchor')))
        if handover and center:
            # Exercise the shared fixed-entry branch with a mocked test-only reference.
            spec['approach_center_references']={'fallen':'test_reference.json'}
        if not withdrawal: spec['multi_completion'] = {'enabled':False}
        anchor_config = spec['task_anchor']
        spec['task_anchor'] = anchor_config if anchors else {'enabled': False}
        spec['vlm_after_a2']['enabled'] = gated
        spec['qwen_service_url'] = ''
        spec['recovery_right_arm_entry'] = {'enabled': False}  # entry motion has separate trajectory tests
        spec['demo_timeout'] = 600
        if bridge_timeout:
            spec['recovery_policy_handoff'].update(timeout=.5,max_joint_step=.00001)
        clock = SimpleNamespace(value=100.)
        counts = dict(normal=0,front=0,multi=0,right=0,fallen=0)
        forced_releases=[]
        right_releases=[]
        submissions = []
        progress_rows = []
        obs_serial = [0]
        arm_commands = []
        resumed_steps=[0]
        reset_calls=[]
        motion_stopped={}
        def finished(skill):
            return counts[skill]>=12 or (skill in motion_stopped and clock.value-motion_stopped[skill]>=(4. if release_wait else (.1 if unified else 1.)))
        def now():
            clock.value += .005
            return clock.value
        class Event:
            def __init__(self): self.flag=False
            def set(self): self.flag=True
            def clear(self): self.flag=False
            def is_set(self): return self.flag
            def wait(self, dt=0): clock.value+=dt; return self.flag
        class Tensor:
            def __init__(self, value): self.value=np.array(value)
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.value
        class Buffers:
            def get(self, key):
                q=env.measured[:7]+env.measured[8:15] if key=='joint_q' else [env.measured[7],env.measured[15]]
                return {'timestamp':[clock.value], 'data':[q]}
            def __getitem__(self,key): return self.get(key)
        env = SimpleNamespace(control_signal_manager=SimpleNamespace(stop_flag=Event()),
            obs_buffer=SimpleNamespace(_progress_lock=threading.Lock(),obs_buffer_data=Buffers(),control_signal_manager=SimpleNamespace(stop_flag=Event())),
            active='normal', measured=[0.]*16, resets=0, closed=False)
        def reset(): env.resets+=1
        def get_obs():
            obs_serial[0]+=1
            return {'observation.state':Tensor(env.measured), '_progress_monitor_observation':
                    dict(observation_id=str(obs_serial[0]),state_timestamps={'joint_q':clock.value,'gripper':clock.value})}
        def step(action):
            submissions.append(env.active)
            counts[env.active]+=1
            if confirmation=='cancel_closed' and env.active=='normal':
                action=list(action);action[15]=.9
            env.measured=list(action)
            env.last_safety_sent_arm_command=list(action[:7])+list(action[8:15])
            clock.value+=.1
            done=env.active=='normal' and counts['normal']>=(12 if anchors else 2)
            if gated:
                if env.active=='normal' and counts[recovery]>=12: resumed_steps[0]+=1
                done=resumed_steps[0]>=3
            return None,0,done,False,{}
        env.reset, env.get_obs, env.step, env.close = reset,get_obs,step,lambda:setattr(env,'closed',True)
        def arm_send(q):
            arm_commands.append(q);env.measured[:7]=q[:7];env.measured[8:15]=q[7:]
            env.last_safety_sent_arm_command=list(q)
        env.safe_control_arm=arm_send
        def hand_open(left,right):
            forced_releases.append((counts[recovery],left,right));env.measured[7]=left;env.measured[15]=right
        env._control_eef=hand_open
        def open_right(target_positions):
            right_releases.append((clock.value,list(target_positions),env.measured[7]))
            if release_respond:env.measured[15]=0.
        env.qiangnao=SimpleNamespace(control_right=open_right)
        class Clients:
            def __init__(self,*a): pass
            def ready(self,skill): return True
            def rpc(self,skill,endpoint):
                if baseline: raise AssertionError('Baseline must not request Progress Monitor metadata')
                return {'progress_monitor':{'enabled':True,'log_path':str(ROOT/anchor_config['progress_log'])}}
            def arm(self): pass
            def reset(self,skill):
                reset_calls.append((skill,counts['normal']))
                if skill in ('front','right') and counts[skill]>=6 and env.measured[15 if skill=='right' else 7]<=.15:
                    motion_stopped.setdefault(skill,clock.value)
            def close(self): pass
            def action(self,skill,obs):
                env.active=skill
                action=[0.]*16
                if anchors and skill=='normal':
                    action[0 if gated else (8 if recovery=='right' else 0)] = .2 + max(0,counts['normal']-5)*.05
                    # No synthetic held parcel: entry still requires open hands.
                    if missing or (auto_release and counts['normal']>=7): action[7]=.9
                    timing=obs['_progress_monitor_observation']
                    progress_rows.append(dict(event='prediction',observation_id=timing['observation_id'],
                        timing=timing,confidence=.99,frame_age_ms=1.,
                        predicted_process=('P1' if bad_resume else 'P3') if finished(recovery) else (('P4' if recovery=='right' else 'P1') if missing else ('P2' if recovery=='right' else 'P2a'))))
                    if gated and counts[recovery]<12:
                        progress_rows[-1]['predicted_process'] = 'P1' if counts['normal']<3 else ('P2' if counts['normal']<6 else 'P2a')
                if skill!='normal': action[15 if skill in ('right','fallen') else 7]=.9 if handover or counts[skill]<6 else 0
                if release_wait and skill==recovery and counts[skill]>=12:action[15 if skill=='right' else 7]=.9
                if handover and skill=='fallen':
                    # Leave enough time for the optional joint bridge and for
                    # actual sent closure feedback to satisfy the stable gate.
                    action[15]=.9 if counts[skill]<20 or counts[skill]>=30 else 0.
                    action[8]=.3 if counts[skill]>=40 else 0.
                if handover and closed_entry and skill=='fallen' and counts[skill]<3:action[15]=0. # Policy itself opens before a new grasp.
                if handover and skill=='normal':action[15]=.9 if closed_entry or counts[recovery]>=12 else 0
                if handover and left_closed_entry and skill=='normal' and counts[recovery]==0:action[7]=.32
                if withdrawal and skill=='multi': action[0]=.4 if assist or counts[skill]<19 else 0
                if no_grasp and skill==recovery:action[7]=action[15]=0.
                return Tensor(action)
        class Votes:
            def __init__(self,*a,**kw): pass
            def reset(self,*a,**kw):
                if confirmation and counts['normal']>=8:confirmation_boundary[0]=True
            def snapshot(self,*a):
                if anchors:
                    label=recovery if counts['normal']>=(1 if gated else 8) and (counts[recovery]<1 if early_normal else not finished(recovery)) else 'normal'
                    if exit_flicker and counts[recovery]>=13 and not any(np.allclose(q,[.16]*14) for q in arm_commands):label='multi'
                    if entry_normal and arm_commands and counts[recovery]==0: label='normal'
                    if no_grasp and counts[recovery]>=1:label='normal'
                    if reselect and any(np.allclose(q,[.05]*14) for q in arm_commands):label='right' if not finished('right') else 'normal'
                    if confirmation or unified:
                        if confirmation in ('cancel','cancel_closed') and confirmation_boundary[0]:label='normal'
                        if confirmation in ('front','right') and confirmation_boundary[0]:
                            label=confirmation if not finished(confirmation) else 'normal'
                        count=2 if label=='multi' else 1
                        if confirmation=='timeout' and confirmation_boundary[0]:count=None
                        return dict(last={'skill':label,'stamp_s':now(),'package_count':count},streak=3,fresh=True,last_seen_mono=now(),last_event='accepted',recent_votes=[{'skill':label,'stamp_s':now()-(4-i)*.01,'package_count':count} for i in range(5)])
                    return dict(last={'skill':label,'stamp_s':now()},streak=3,fresh=True,last_seen_mono=now(),last_event='accepted',recent_votes=[{'skill':label,'stamp_s':now()-(4-i)*.01,'handover_ready':bool(handover_visual and finished(recovery))} for i in range(5)])
                if counts['normal']==0: label='normal'
                elif not finished('front'): label='front'
                elif counts['multi']<12: label='multi'
                else: label='normal'
                return dict(last={'skill':label,'stamp_s':now()},streak=3,fresh=True,last_seen_mono=now(),last_event='accepted',recent_votes=[{'skill':label,'stamp_s':now()-(4-i)*.01,'handover_ready':bool(handover_visual and finished(recovery))} for i in range(5)])
        class Reader:
            error=None
            def __init__(self,*a,**kw): pass
            def start(self): pass
            def join(self,**kw): pass
        class Children:
            def __init__(self,*a): pass
            def start(self,*a): pass
            def check(self): pass
            def close(self): pass
        cfg=SimpleNamespace(inference=SimpleNamespace(max_episode_steps=1000),
                            env=SimpleNamespace(obs_key_map={'joint_q':{'topic':'/sensors_data_raw','handle':{'params':{'slice':[[0,7],[7,14]]}}}},limits={'joint_q':{'min':[-3]*14,'max':[3]*14}}))
        class Tail:
            def __init__(self,*a): pass
            def poll(self):
                rows=progress_rows[:];progress_rows.clear();return rows
        rospy=SimpleNamespace(Time=SimpleNamespace(now=lambda:SimpleNamespace(to_sec=lambda:clock.value)),is_shutdown=lambda:False)
        logger=SimpleNamespace(info=lambda *a,**kw:None,warning=lambda *a,**kw:None)
        with TemporaryDirectory() as tmp:
            if withdrawal:
                reference=Path(tmp)/'ends.json'
                reference.write_text(json.dumps({'references':[{'q':[0.]*7,'episode':5}]}))
                spec['multi_completion']['reference_path']=str(reference)
            manifest=Path(tmp)/'service.json'
            manifest.write_text(json.dumps(dict(token='test',expected_servers=spec['expected_servers'])))
            spec['skill_service_manifest']=str(manifest)
            if anchors: spec['task_anchor']['progress_log']=str(ROOT/anchor_config['progress_log'])
            if bag_last:cfg.inference.go_bag_path='start.bag'
            with patch.multiple(runner,ROOT=Path(tmp),validate_deployment=lambda p:cfg,
                                SkillClients=Clients,FreshVotes=Votes,MonitorReader=Reader,OwnedProcesses=Children,
                                time=SimpleNamespace(monotonic=now,time=lambda:clock.value+1000),
                                threading=SimpleNamespace(Event=Event,Lock=threading.Lock),
                                signal=SimpleNamespace(SIGINT=2,SIGTERM=15,SIGUSR1=10,SIGUSR2=12,signal=lambda *a:None)), \
                 patch('kuavo_deploy.utils.task_anchor.ProgressTail',Tail), \
                 patch('kuavo_deploy.utils.precontact_entry.select_live',return_value={'target':[.05]*14,'source':'test visual candidate'}), \
                 patch('kuavo_deploy.utils.normal_handoff.load_handoff',return_value={'target':[.16]*14,'source':'test Normal handoff'}), \
                 patch('kuavo_deploy.utils.handover_resume.load_reference',return_value={'target':[.1]*14,'source':'fake Normal early handover pose'}), \
                 patch('kuavo_deploy.utils.handover_completion.terminal_ready',side_effect=lambda state,c: bool(not handover_visual and state is not None and state[8]>=.3)), \
                 patch('kuavo_deploy.utils.approach_entry.load_reference',return_value={'target':[.05]*14,'source':'test approach center'}), \
                 patch('kuavo_deploy.utils.bag_initial_entry.load_last_command',return_value={'target':[.12]*14,'bag_path':'start.bag'}), \
                 patch('kuavo_deploy.utils.bag_initial_entry.load_reference',return_value={'target':[.05]*14,'bag_path':'fake.bag'}), \
                 patch.dict('sys.modules',{'rospy':rospy,
                    'kuavo_deploy.src.scripts.script':SimpleNamespace(ArmMove=lambda cfg:SimpleNamespace(env=env)),
                    'kuavo_deploy.utils.logging_utils':SimpleNamespace(setup_logger=lambda *a:logger)}):
                if bad_resume or missing or (gated and not baseline) or confirmation=='timeout' or not release_respond or bridge_timeout:
                    with self.assertRaises((RuntimeError,TimeoutError)):
                        runner.execute(ROOT/'configs/deploy/deploy_lingbot_package.yaml',spec)
                else:
                    runner.execute(ROOT/'configs/deploy/deploy_lingbot_package.yaml',spec)
            file=next((Path(tmp)/'outputs/skill_demo').glob('*/decisions.jsonl'))
            rows=[json.loads(line) for line in file.read_text().splitlines()]
        if bridge_timeout:
            self.assertTrue([r for r in rows if r['event']=='fault' and 'handoff did not converge' in r['error']])
            sent=[r for r in rows if r['event']=='action_submission' and r['active_skill']=='fallen']
            self.assertTrue(sent)
            self.assertTrue(all(r['action'][15]<=.15 for r in sent))
            self.assertFalse([r for r in rows if r.get('state')=='NORMAL_RESUMED'])
            return
        if not release_respond:
            self.assertTrue(right_releases)
            self.assertEqual(forced_releases,[])
            self.assertTrue(all(values==[0,100,0,0,0,0] and left==.32 for _,values,left in right_releases))
            self.assertTrue([r for r in rows if r['event']=='fault' and 'did not open' in r['error']])
            self.assertFalse([r for r in rows if r.get('state') in ('VISUAL_ENTRY_PREPOSITIONING','RECOVERING')])
            return
        if unified:
            self.assertFalse([r for r in rows if r['event']=='fault'])
            self.assertTrue([r for r in rows if r['event']=='failure_request_latched'])
            self.assertTrue([r for r in rows if r['event']=='completed_recovery_scene'])
            self.assertTrue([r for r in rows if r.get('state')=='NORMAL_RESUMED'])
            for i,r in enumerate(rows):
                if r.get('state')=='VERIFY_RECOVERY':
                    end=next(j for j in range(i+1,len(rows)) if rows[j].get('state') in ('NORMAL_RESUMED','RECOVERY_HANDOFF_PENDING'))
                    self.assertFalse([x for x in rows[i:end] if x['event']=='action_submission'])
            if reselect:
                self.assertEqual([r['active_skill'] for r in rows if r.get('state')=='RECOVERING'],['front','right'])
                handed=next(i for i,r in enumerate(rows) if r.get('state')=='RECOVERY_HANDOFF_PENDING')
                next_entry=next(i for i in range(handed+1,len(rows)) if rows[i].get('state')=='RECOVERING')
                self.assertFalse([r for r in rows[handed:next_entry] if r['event']=='action_submission'])
            if recovery=='multi':
                self.assertTrue([r for r in rows if r.get('state')=='MULTI_RETURN_TO_NORMAL_APPROACH'])
            return
        if release_wait:
            verified=next(r for r in rows if r.get('state')=='VERIFY_RECOVERY')
            resumed=next(r for r in rows if r.get('state')=='NORMAL_RESUMED')
            self.assertGreater(resumed['wall_s']-verified['wall_s'],4.)
            self.assertFalse([r for r in rows if r['event']=='action_submission' and verified['wall_s']<=r['wall_s']<resumed['wall_s']])
            self.assertTrue([r for r in rows if r['event']=='recovery_motion_latched'])
            return
        if confirmation:
            stopped=next(i for i,r in enumerate(rows) if r.get('state')=='STOPPING_NORMAL')
            decision=next(i for i,r in enumerate(rows) if r['event'] in ('multi_request_latched','multi_candidate_reclassified') or r.get('state')=='MULTI_CANDIDATE_REJECTED' or r['event']=='fault')
            self.assertFalse([r for r in rows[stopped:decision] if r['event']=='action_submission'])
            if confirmation=='timeout':
                self.assertTrue([r for r in rows if r['event']=='fault' and 'unresolved' in r.get('error','')])
                self.assertFalse([r for r in rows if r.get('state')=='RECOVERING'])
            elif confirmation in ('cancel','cancel_closed'):
                self.assertTrue([r for r in rows if r.get('state')=='MULTI_CANDIDATE_REJECTED'])
                self.assertFalse([r for r in rows if r.get('state')=='RECOVERING'])
            elif confirmation in ('front','right'):
                self.assertTrue([r for r in rows if r['event']=='multi_candidate_reclassified' and r['requested_skill']==confirmation])
                self.assertEqual([r['active_skill'] for r in rows if r.get('state')=='RECOVERING'],[confirmation])
            else:
                self.assertTrue([r for r in rows if r['event']=='multi_request_latched'])
                self.assertTrue([r for r in rows if r.get('state')=='RECOVERING'])
            return
        if handover:
            self.assertFalse([r for r in rows if r['event']=='fault'])
            self.assertEqual(env.resets,1)
            self.assertEqual(forced_releases,[])
            self.assertTrue([r for r in rows if r.get('state')=='NORMAL_RESUMED'])
            self.assertTrue([r for r in rows if r.get('state')=='HANDOVER_TO_NORMAL_PREPOSITIONING'])
            self.assertTrue([r for r in rows if r.get('state')=='HANDOVER_NORMAL_READY'])
            grasps=[r for r in rows if r['event']=='recovery_gripper_stage' and r.get('confirmed_grasps')==2]
            self.assertTrue(grasps)
            verify=next(r for r in rows if r.get('state')=='VERIFY_RECOVERY')
            self.assertGreaterEqual(verify['wall_s'],grasps[0]['wall_s'])
            self.assertTrue([r for r in rows if r['event']=='eef_preserved_on_switch'])
            bridge=[r for r in rows if r['event']=='recovery_policy_handoff_action']
            self.assertTrue(bridge)
            self.assertEqual(bridge[0]['stage'],'bridging')
            self.assertEqual(bridge[-1]['stage'],'accepted_policy')
            self.assertTrue(all(r['sent_action'][15]<=.15 for r in bridge if r['grippers_held']))
            started=next(r for r in rows if r['event']=='recovery_policy_handoff_started')
            previous=np.asarray(started['seed_action'])
            for item in bridge:
                sent=np.asarray(item['sent_action']);indices=np.r_[0:7,8:15]
                self.assertLessEqual(float(abs(sent[indices]-previous[indices]).max()),.025+1e-10)
                previous=sent
            self.assertEqual(bool([r for r in rows if r['event']=='entry_interpolation_skipped']),direct)
            if closed_entry:
                self.assertTrue(right_releases)
                self.assertTrue(all(values==[0,100,0,0,0,0] for _,values,_ in right_releases))
                opened=next(r for r in rows if r.get('state')=='RIGHT_HAND_OPEN_BEFORE_RECOVERY')
                self.assertGreaterEqual(opened['mono_s']-right_releases[0][0],spec['handover_entry_release']['stable_seconds'])
                entry=next(r for r in rows if r.get('state')==('CURRENT_POSE_READY' if direct else ('VISUAL_ENTRY_PREPOSITIONING' if visual else 'APPROACH_CENTER_PREPOSITIONING')))
                self.assertGreaterEqual(entry['wall_s'],opened['wall_s'])
            if left_closed_entry:
                policy=next(r for r in rows if r['event']=='entry_gripper_policy')
                self.assertEqual(policy['measured_hands'],[.32,0.])
                self.assertFalse(policy['left_closure_blocks_entry'])
                ready=next(r for r in rows if r.get('state') in ('VISUAL_ENTRY_READY','APPROACH_CENTER_READY'))
                first=next(r for r in rows if r['event']=='action_submission' and r['active_skill']=='fallen')
                self.assertLess(ready['wall_s'],first['wall_s'])
                self.assertTrue([r for r in rows if r['event']=='paired_motion_arrived' and r['wall_s']<first['wall_s']])
            if visual:
                ready=next(r for r in rows if r.get('state')=='VISUAL_ENTRY_READY')
                recovery_action=next(r for r in rows if r['event']=='action_submission' and r['active_skill']=='fallen')
                self.assertLess(ready['wall_s'],recovery_action['wall_s'])
            if direct:
                self.assertTrue([r for r in rows if r.get('state')=='CURRENT_POSE_READY'])
                recovery_start=next(r['wall_s'] for r in rows if r.get('state')=='RECOVERING')
                self.assertFalse([r for r in rows if r['wall_s']<recovery_start and (r['event']=='paired_motion_started' or r.get('state')=='APPROACH_CENTER_PREPOSITIONING')])
            actions=[r for r in rows if r['event']=='action_submission']
            first_normal=next(i for i,r in enumerate(actions) if r['active_skill']=='normal' and any(x['active_skill']=='fallen' for x in actions[:i]))
            self.assertGreater(actions[first_normal-1]['action'][15],.5)
            self.assertGreater(actions[first_normal]['action'][15],.5)
            return
        if gated and not baseline:
            self.assertTrue([r for r in rows if r.get('state')=='STOPPING_NORMAL'])
            self.assertFalse([r for r in rows if r.get('state')=='A2_OBSERVED_VLM_ENABLED'])
            self.assertTrue([r for r in rows if r['event']=='fault' and 'anchor' in r.get('error','').lower()])
            self.assertFalse([r for r in rows if r.get('state')=='RECOVERING'])
            return
        if missing or bad_resume:
            self.assertTrue([r for r in rows if r['event']=='fault'])
            self.assertEqual(counts['normal'],8)
            if missing:
                self.assertEqual(counts[recovery],0)
                self.assertTrue(arm_commands)
                self.assertTrue(all(np.allclose(q,arm_commands[0]) for q in arm_commands)) # Hold only; no rollback movement.
            else:
                self.assertGreater(counts[recovery],0)
            self.assertTrue(env.closed)
            return
        self.assertFalse([r for r in rows if r['event']=='fault'])
        self.assertFalse([r for r in rows if r.get('state')=='VERIFY_SWITCH'])
        self.assertFalse([r for r in rows if r.get('phase') in ('before_entry','after_entry')])
        self.assertTrue([r for r in rows if r['event']=='entry_precheck_skipped'])
        self.assertTrue([r for r in rows if r['event']=='entry_postcheck_skipped'])
        if transition and no_grasp:
            cancelled=[r for r in rows if r.get('state')=='RECOVERY_CANCELLED']
            self.assertTrue(cancelled);self.assertTrue(all(r['success'] is False for r in cancelled))
            self.assertFalse([r for r in rows if r.get('state')=='NORMAL_RESUMED'])
            return
        if transition and (reselect or cancel_entry):
            self.assertGreater(counts[recovery],0)
            first=next(r for r in rows if r.get('state')=='RECOVERING')
            self.assertEqual(first['active_skill'],recovery)
            self.assertFalse([r for r in rows if r['event']=='entry_reselected'])
            return
        if exit_flicker:
            latch=next(r for r in rows if r['event']=='multi_exit_grace_started')
            later=[r for r in rows if r['event']=='action_submission' and r['active_skill']=='multi' and r['wall_s']>latch['wall_s']]
            self.assertTrue(later)
            self.assertTrue(all(r['action'][7]==0 and r['action'][15]==0 for r in later))
        self.assertFalse([r for r in rows if r.get('state')=='RECOVERY_CANCELLED_NORMAL_RESUMED'])
        if early_normal:
            released=[r for r in rows if r['event']=='recovery_gripper_stage' and r['stage']=='released']
            self.assertTrue(released)
            self.assertTrue(all(r['completed_cycles']>=1 for r in released))
        if recovery=='multi' and anchors:
            started=next(r for r in rows if r['event']=='multi_exit_grace_started')
            elapsed=next(r for r in rows if r['event']=='multi_exit_grace_elapsed')
            self.assertEqual(started['seconds'],3.)
            self.assertGreaterEqual(elapsed['wall_s']-started['wall_s'],2.99)
            self.assertFalse([r for r in rows if r.get('state')=='MULTI_CONTROLLER_WITHDRAWAL'])
            resumed=next(r for r in rows if r.get('state')=='NORMAL_RESUMED')
            self.assertEqual(resumed['completion_source'],'timed_grace')
            stopped=next(r for r in rows if r.get('state')=='VERIFY_RECOVERY')
            if handoff:
                returned=next(r for r in rows if r.get('state')=='MULTI_NORMAL_APPROACH_READY')
                self.assertEqual(returned['target'],[.16]*14)
                self.assertFalse([r for r in rows if r.get('state') in ('MULTI_ENTRY_RETURNED','MULTI_BAG_LAST_RETURNED')])
            elif bag_last:
                returned=next(r for r in rows if r.get('state')=='MULTI_BAG_LAST_RETURNED')
                self.assertEqual(returned['target'],[.12]*14)
                self.assertFalse([r for r in rows if r.get('state')=='MULTI_ENTRY_RETURNED'])
            else:
                saved=next(r for r in rows if r['event']=='multi_entry_pose_saved')
                returned=next(r for r in rows if r.get('state')=='MULTI_ENTRY_RETURNED')
                self.assertEqual(returned['target'],saved['target'])
            self.assertLess(stopped['wall_s'], returned['wall_s'])
            self.assertLessEqual(returned['wall_s'], resumed['wall_s'])
            self.assertTrue([r for r in rows if r['event']=='paired_motion_started' and stopped['wall_s']<=r['wall_s']<=returned['wall_s']])
        if auto_release:
            self.assertTrue([r for r in rows if r.get('state')=='HANDS_OPEN_BEFORE_RECOVERY'])
        if baseline:
            states=[r.get('state') for r in rows]
            self.assertIn('APPROACH_CENTER_READY' if center else 'BAG_INITIAL_READY',states)
            if center:
                self.assertFalse([r for r in rows if r['event'].startswith('entry_visual')])
                self.assertEqual(len([r for r in rows if r['event']=='approach_center_reference']),3)
            self.assertNotIn('ANCHOR_ROLLBACK',states)
            self.assertNotIn('NORMAL_ANCHOR_ALIGNMENT',states)
            self.assertNotIn('VERIFY_NORMAL_CONTINUATION',states)
            self.assertTrue(arm_commands)
            self.assertEqual([r['active_skill'] for r in rows if r.get('state')=='RECOVERING'],[recovery])
            self.assertTrue(any(r.get('stage')=='released' for r in rows))
            return
        if anchors:
            states=[r.get('state') for r in rows]
            self.assertEqual([r['active_skill'] for r in rows if r.get('state')=='RECOVERING'],[recovery])
            if recovery in ('front','multi','right'):
                for state in (['ANCHOR_ROLLBACK','RECOVERY_HISTORY_ENTRY_READY'] if recovery=='multi' else ['ANCHOR_ROLLBACK','RECOVERY_HISTORY_ENTRY_READY','NORMAL_ANCHOR_ALIGNMENT','VERIFY_NORMAL_CONTINUATION']):
                    self.assertIn(state,states)
                self.assertTrue(arm_commands)
            if recovery in ('front','multi','right'):
                selected=next(r for r in rows if r['event']=='anchor_pair_selected')
                self.assertEqual(set(selected['arms']),{'left','right'})
                self.assertEqual(selected['mode'],'independent_direct_interpolation')
            if gated:
                self.assertFalse([r for r in rows if r.get('state')=='A2_OBSERVED_VLM_ENABLED'])
                self.assertTrue([r for r in rows if r.get('state')=='STOPPING_NORMAL'])
            if recovery in ('front','right'):
                self.assertTrue(any(r['event']=='normal_continuation_confirmed' for r in rows))
            self.assertEqual(env.resets,1)
            return
        self.assertEqual([r['active_skill'] for r in rows if r.get('state')=='RECOVERING'],['front','multi'])
        # One initial Normal action, three complete recoveries, one final Normal action.
        self.assertEqual(submissions[0],'normal')
        self.assertEqual(submissions[-1],'normal')
        self.assertNotIn('normal',submissions[1:-1])
        stages=[r for r in rows if r['event']=='recovery_gripper_stage']
        self.assertTrue(any(r['active_skill']=='multi' and r['arm']=='left' and r['stage']=='released' for r in stages))
        self.assertEqual(env.resets,1)
        self.assertTrue(env.closed)


if __name__=='__main__': unittest.main()
