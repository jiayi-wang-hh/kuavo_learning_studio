"""Pure independent-anchor and direct-interpolation tests; no robot interfaces."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from kuavo_deploy.utils.task_anchor import ArmMemory,AnchorTransition,ProgressTail,NoHistoryAnchor,move_arm,validate_config


def config():
    return dict(enabled=True,history_seconds=30.,max_progress_age=3.5,confidence=.7,
                candidate_seconds=.3,max_sample_gap=.3,candidate_speed=.05,stationary_delta=.015,motion_speed=.1,
                open_threshold=.15,pose_tolerance=.04,max_transition_delta=2.,resume_timeout=12.,resume_hits=2,
                skills={s:dict(arm=a,resume_processes=['P2a','P3']) for s,a in [('front','left'),('multi','left'),('right','right')]},
                motion=dict(duration=.1,rate_hz=100,max_velocity=.25,max_acceleration=.5,
                            arrival_tolerance=.04,left_hold_tolerance=.1,arrival_timeout=3.,stable_seconds=.1))


class IndependentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.events=[];self.m=ArmMemory(config(),lambda e,**kw:self.events.append((e,kw)))

    def history(self):
        # Left: idle at 0, moves to .3, then idles at .3.
        # Right: remains idle longer, then moves to .4.
        for n in range(21):
            q=[0.]*16
            q[0]=0 if n<6 else min(.3,(n-5)*.1)
            q[8]=0 if n<15 else min(.4,(n-14)*.1)
            self.m.sample(1+n*.1,q,100+n*.1)
        return q

    def test_each_arm_uses_its_own_pre_movement_time(self):
        self.history();pair=self.m.select('multi',3.1)
        self.assertEqual(pair['arms']['left']['q'][0],0)
        self.assertEqual(pair['arms']['right']['q'][0],0)
        self.assertLess(pair['arms']['left']['stamp'],pair['arms']['right']['stamp'])
        self.assertEqual(pair['mode'],'independent_direct_interpolation')

    def test_other_closed_hand_does_not_disqualify_single_arm_history(self):
        self.history()
        for sample in self.m.samples:sample['state'][15]=.9
        self.assertEqual(self.m.select_arm('left',3.1)['q'][0],0)
        with self.assertRaises(NoHistoryAnchor):self.m.select_arm('right',3.1)

    def test_stationary_current_arm_does_not_need_progress_or_executed_commands(self):
        for n in range(6):self.m.sample(1+n*.1,[0.]*16,100+n*.1)
        self.assertFalse(self.m.select_arm('right',1.6)['motion_seen'])
        self.assertEqual(self.m.select('right',1.6)['arms']['left']['q'],[0.]*7)

    def test_trigger_cutoff_excludes_post_stop_pose(self):
        self.history();p=self.m.select('multi',3.1,cutoff=2.5)
        self.assertLessEqual(p['arms']['left']['stamp'],2.5)
        self.assertLessEqual(p['arms']['right']['stamp'],2.5)

    def test_closed_moving_hand_rejects_its_anchors(self):
        self.history()
        for r in self.m.samples:r['state'][7]=.9
        with self.assertRaises(NoHistoryAnchor):self.m.select('multi',3.1)

    def test_stale_and_discontinuous_history_reject(self):
        self.history()
        with self.assertRaises(NoHistoryAnchor):self.m.select('multi',40.)
        self.m.samples=type(self.m.samples)([self.m.samples[0],self.m.samples[-1]])
        with self.assertRaises(NoHistoryAnchor):self.m.select('multi',3.1)

    def test_pair_return_uses_one_direct_move_per_changed_arm(self):
        state=self.history();moves=[]
        def move(arm,q):
            start=0 if arm=='left' else 8;state[start:start+7]=q;moves.append((arm,q[:]))
        tr=AnchorTransition(config(),self.m,move,lambda:(3.1,state[:]),lambda *a,**k:None)
        tr.enter('multi',3.1)
        self.assertEqual([arm for arm,_ in moves],['left','right'])
        self.assertEqual(state[0],0);self.assertEqual(state[8],0)
        self.m.clear('skill_switch');state[0]=.5;state[8]=.6;moves.clear()
        self.assertEqual(tr.leave('multi'),['P2a','P3'])
        self.assertEqual([arm for arm,_ in moves],['left','right'])
        self.assertEqual(state[0],0);self.assertEqual(state[8],0)

    def test_current_idle_arm_is_held_while_other_returns(self):
        state=self.history();state[8]=0;moves=[]
        def move(arm,q):
            i=0 if arm=='left' else 8;state[i:i+7]=q;moves.append(arm)
        tr=AnchorTransition(config(),self.m,move,lambda:(3.1,state[:]),lambda *a,**k:None)
        tr.enter('multi',3.1);self.assertEqual(moves,['left'])

    def test_held_parcel_and_missing_second_anchor_submit_nothing(self):
        state=self.history();moves=[];state[7]=.9
        tr=AnchorTransition(config(),self.m,lambda *a:moves.append(a),lambda:(3.1,state[:]),lambda *a,**k:None)
        with self.assertRaises(RuntimeError):tr.enter('multi',3.1)
        self.assertFalse(moves)
        state[7]=0
        for r in self.m.samples:r['state'][15]=.9
        with self.assertRaises(NoHistoryAnchor):tr.enter('multi',3.1)
        self.assertFalse(moves)

    def test_both_displacements_are_checked_before_first_motion(self):
        state=self.history();state[8]=3.;moves=[]
        tr=AnchorTransition(config(),self.m,lambda *a:moves.append(a),lambda:(3.1,state[:]),lambda *a,**k:None)
        with self.assertRaises(RuntimeError):tr.enter('multi',3.1)
        self.assertFalse(moves)

    def test_encoder_jitter_is_not_a_task_motion(self):
        for n in range(60):
            q=[0.]*16;q[0]=.0005 if n%2 else -.0005
            self.m.sample(1+n*.01,q,100+n*.01)
        self.assertFalse(self.m.select_arm('left',1.6)['motion_seen'])

    def test_a_persistent_close_command_disqualifies_open_feedback(self):
        self.history()
        self.m.actions.append(dict(stamp=.5,action=[0.]*7+[.9]+[0.]*8))
        with self.assertRaises(NoHistoryAnchor):self.m.select_arm('left',3.1)

    def test_clock_reverse_clears_memory(self):
        self.history();self.m.sample(.5,[0.]*16,101.)
        self.assertFalse(self.m.samples)

    def test_unknown_request_and_duplicate_prediction_are_not_bound(self):
        row=dict(event='prediction',observation_id='x',timing={'observation_id':'x'},frame_age_ms=1.,confidence=.9,predicted_process='P2')
        self.assertIsNone(self.m.prediction(row,100.))
        self.m.request('x',1.,[0.]*16,100.)
        self.assertIsNotNone(self.m.prediction(row,100.1))
        self.assertIsNone(self.m.prediction(row,100.2))


class MotionAndConfigTests(unittest.TestCase):
    def test_bounded_move_holds_other_arm_and_sends_no_hand_commands(self):
        for side in ('left','right'):
            state=[0.]*16;now=[1.];sent=[]
            def send(q):
                self.assertEqual(len(q),14);state[:7]=q[:7];state[8:15]=q[7:];sent.append(q)
            move_arm(side,[.1]*7,config(),lambda:(now[0],state[:]),send,lambda:None,
                     lambda dt:now.__setitem__(0,now[0]+dt),lambda:now[0],lambda *a,**k:None,[-3]*14,[3]*14)
            held=slice(7,14) if side=='left' else slice(0,7)
            self.assertTrue(all(q[held]==[0.]*7 for q in sent))

    def test_no_fixed_pose_catalog_or_phase_filter_required(self):
        validate_config(config())
        c=config();c['motion']['max_velocity']=float('nan')
        with self.assertRaises(ValueError):validate_config(c)

    def test_tail_ignores_old_lines_and_handles_partial_json(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'log';p.write_text('{"event":"old"}\n');tail=ProgressTail(p)
            with p.open('a') as f:f.write('{"event":')
            self.assertEqual(tail.poll(),[])
            with p.open('a') as f:f.write('"new"}\n')
            self.assertEqual(tail.poll(),[{'event':'new'}]);p.write_text('')
            with self.assertRaises(RuntimeError):tail.poll()


if __name__=='__main__':unittest.main()


class FixedHeldArmTests(unittest.TestCase):
    def test_retry_preserves_original_hold_for_both_sides(self):
        from unittest.mock import patch
        original=[.02]*7+[.03]*7
        for side in ('left','right'):
            with self.subTest(side=side), patch('kuavo_deploy.utils.task_anchor.move_right_arm') as motion:
                move_arm(side,[.1]*7,config(),lambda:(1.,[0.]*16),lambda q:None,
                         lambda:None,lambda t:None,lambda:1.,lambda *a,**kw:None,
                         [-3.]*14,[3.]*14,hold_command=original)
                expected=original[7:]+original[:7] if side=='left' else original
                self.assertEqual(motion.call_args.kwargs['previous_command'],expected)
