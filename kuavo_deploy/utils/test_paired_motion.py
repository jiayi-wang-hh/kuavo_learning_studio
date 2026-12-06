import unittest
from .paired_motion import move_both


class PairedTests(unittest.TestCase):
    def test_shared_phase_and_arrival(self):
        now=[0.];q=[0.]*16;commands=[]
        cfg=dict(max_transition_delta=2.,open_threshold=.15,motion=dict(duration=.1,rate_hz=100,
            max_velocity=.35,max_acceleration=.7,arrival_timeout=1.,stable_seconds=.1,arrival_tolerance=.04))
        def send(a):commands.append(a);q[:7]=a[:7];q[8:15]=a[7:]
        move_both([.1]*7+[.2]*7,cfg,lambda:(now[0],q[:]),send,lambda:None,
                  lambda dt:now.__setitem__(0,now[0]+dt),lambda:now[0],lambda *a,**kw:None,[-3]*14,[3]*14)
        self.assertTrue(any(0<a[0]<.1 and 0<a[7]<.2 for a in commands))
        self.assertTrue(all(abs(a[7]-2*a[0])<1e-8 for a in commands))

    def test_held_interpolation_moves_both_arms_without_changing_eef(self):
        from .handover_resume import holding_guard
        now=[0.];q=[0.]*16;q[15]=.6;commands=[]
        cfg=dict(max_transition_delta=2.,open_threshold=.15,motion=dict(duration=.1,rate_hz=100,
            max_velocity=.35,max_acceleration=.7,arrival_timeout=1.,stable_seconds=.1,arrival_tolerance=.04))
        def send(a):commands.append(a);q[:7]=a[:7];q[8:15]=a[7:]
        move_both([.1]*7+[.2]*7,cfg,lambda:(now[0],q[:]),send,lambda:None,
            lambda dt:now.__setitem__(0,now[0]+dt),lambda:now[0],lambda *a,**kw:None,
            [-3]*14,[3]*14,gripper_check=holding_guard(0.))
        self.assertEqual(q[7],0.);self.assertEqual(q[15],.6)
        self.assertTrue(all(abs(a[7]-2*a[0])<1e-8 for a in commands))

    def test_closed_hand_before_motion_is_rejected(self):
        q=[0.]*16;q[7]=.9
        cfg=dict(max_transition_delta=2.,open_threshold=.15,motion=dict(duration=.1,rate_hz=100,max_velocity=.35,max_acceleration=.7))
        with self.assertRaisesRegex(RuntimeError,'hands open'):
            move_both([.1]*14,cfg,lambda:(1.,q),lambda a:self.fail('sent'),lambda:None,
                      lambda dt:None,lambda:1.,lambda *a,**kw:None,[-3]*14,[3]*14)

    def test_first_command_keeps_previous_target_despite_feedback_offset(self):
        now=[0.];q=[0.]*16;commands=[]
        previous=[.04]*14
        cfg=dict(max_transition_delta=2.,open_threshold=.15,motion=dict(duration=.1,rate_hz=100,
            max_velocity=.35,max_acceleration=.7,arrival_timeout=1.,stable_seconds=.1,
            arrival_tolerance=.04,left_hold_tolerance=.1))
        def send(a):
            commands.append(a[:]);q[:7]=a[:7];q[8:15]=a[7:]
        move_both([.1]*14,cfg,lambda:(now[0],q[:]),send,lambda:None,
                  lambda dt:now.__setitem__(0,now[0]+dt),lambda:now[0],lambda *a,**kw:None,
                  [-3]*14,[3]*14,previous_command=previous)
        self.assertEqual(commands[0],previous)
        self.assertTrue(all(max(abs(x-y) for x,y in zip(a,b))<=.35/100+1e-8
                            for a,b in zip(commands,commands[1:])))
        q[:7]=[0.]*7;q[8:15]=[0.]*7
        with self.assertRaisesRegex(RuntimeError,'tracking error'):
            move_both([.1]*14,cfg,lambda:(0.,q[:]),lambda a:self.fail('sent'),lambda:None,
                      lambda dt:None,lambda:0.,lambda *a,**kw:None,[-3]*14,[3]*14,
                      previous_command=[.2]*14)

    def test_processing_time_is_subtracted_and_no_catchup_bursts(self):
        for send_cost in (.003,.02):
            with self.subTest(send_cost=send_cost):
                now=[0.];state=[0.]*16;sent=[];events=[]
                cfg=dict(max_transition_delta=2.,open_threshold=.15,motion=dict(duration=.2,rate_hz=100,
                    max_velocity=.4,max_acceleration=.8,arrival_timeout=1.,stable_seconds=.1,arrival_tolerance=.04))
                def read():
                    now[0]+=.002
                    return now[0],state[:]
                def send(q):
                    sent.append(now[0]);state[:7]=q[:7];state[8:15]=q[7:]
                    now[0]+=send_cost
                move_both([.01]*14,cfg,read,send,lambda:None,
                          lambda dt:now.__setitem__(0,now[0]+dt),lambda:now[0],
                          lambda e,**kw:events.append((e,kw)),[-3]*14,[3]*14)
                finished=next(kw for e,kw in events if e=='paired_motion_trajectory_finished')
                self.assertTrue(all(b-a>=.01-1e-8 for a,b in zip(sent,sent[1:])))
                if send_cost<.01:
                    self.assertLess(finished['command_seconds'],finished['planned_seconds']+.02)
                else:
                    self.assertGreater(finished['command_seconds'],finished['planned_seconds'])
                self.assertEqual(finished['command_samples'],finished['steps']+1)
                self.assertLess(len([e for e,kw in events if e=='paired_motion_command']),finished['command_samples'])
                arrived=next(kw for e,kw in events if e=='paired_motion_arrived')
                self.assertGreaterEqual(arrived['arrival_wait_seconds'],.1)
