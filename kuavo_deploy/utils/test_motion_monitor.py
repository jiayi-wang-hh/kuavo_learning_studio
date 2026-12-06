import unittest
from types import SimpleNamespace
from .motion_monitor import move_with_fresh_vision


class MotionMonitorTests(unittest.TestCase):
    def run_case(self, recover=True, close=False, abort=False):
        time=[0.];fresh=[True];q=[0.]*16;starts=[];events=[];commands=[]
        def check():
            if abort and time[0]>.1:raise InterruptedError('stop')
        def wait(dt):
            time[0]+=dt
            if recover and time[0]>=.15:fresh[0]=True
        def move(guard):
            starts.append(q[0])
            guard();commands.append(time[0])
            if len(starts)==1:
                q[0]=.2;fresh[0]=False
                if close:q[7]=.9
                guard()
            q[0]=1.
        move_with_fresh_vision(move,lambda:fresh[0],check,lambda:(time[0],q[:]),
            SimpleNamespace(wait=wait),lambda:time[0],.3,
            lambda e,**kw:events.append(e),'bag_initial:left')
        return starts,events,commands

    def test_resume_replans_from_measured_pose_without_commands_during_wait(self):
        starts,events,commands=self.run_case()
        self.assertEqual(starts,[0.,.2])
        self.assertEqual(events,['motion_waiting_for_vlm','motion_replanning_after_vlm'])
        self.assertEqual(len(commands),2)
        self.assertEqual(commands[0],0.)
        self.assertAlmostEqual(commands[1],.15)

    def test_brief_classification_expiry_does_not_interrupt_healthy_monitor(self):
        calls=[];events=[]
        def move(check):
            calls.append('start')
            for _ in range(5):check()
        move_with_fresh_vision(move,lambda:False,lambda:None,lambda:(0.,[0.]*16),
            SimpleNamespace(wait=lambda t:None),lambda:0.,15.,
            lambda e,**kw:events.append(e),'anchor:left',healthy=lambda:True)
        self.assertEqual(calls,['start'])
        self.assertEqual(events,[])

    def test_handover_wait_preserves_closed_right_hand_with_feedback_guard(self):
        from .handover_resume import holding_guard
        t=[0.];fresh=[False];state=[0.]*16;state[15]=.6;starts=[]
        def wait(dt):
            t[0]+=dt
            if t[0]>=.1:fresh[0]=True
        def move(check):starts.append(t[0]);check()
        move_with_fresh_vision(move,lambda:fresh[0],lambda:None,lambda:(t[0],state[:]),
            SimpleNamespace(wait=wait),lambda:t[0],.3,lambda *a,**kw:None,'handover',
            gripper_check=holding_guard(0.))
        self.assertEqual(state[15],.6)
        self.assertGreaterEqual(starts[-1],.1)

    def test_handover_entry_wait_allows_left_closed_but_rejects_right_closure(self):
        from .handover_entry import check_entry_grippers
        for right_closes in (False,True):
            with self.subTest(right_closes=right_closes):
                t=[0.];state=[0.]*16;state[7]=.32
                def wait(dt):
                    t[0]+=dt
                    if right_closes:state[15]=.4
                def move(check):check()
                run=lambda:move_with_fresh_vision(move,lambda:t[0]>=.1,lambda:None,
                    lambda:(t[0],state[:]),SimpleNamespace(wait=wait),lambda:t[0],.3,
                    lambda *a,**kw:None,'handover_entry',
                    gripper_check=lambda s:check_entry_grippers(s,.15))
                if right_closes:
                    with self.assertRaisesRegex(RuntimeError,'right hand open'):run()
                else:
                    run()
                    self.assertEqual(state[7],.32)

    def test_persistent_expiry_exits(self):
        with self.assertRaises(TimeoutError):self.run_case(recover=False)

    def test_stop_during_wait_propagates(self):
        with self.assertRaises(InterruptedError):self.run_case(recover=False,abort=True)

    def test_closed_hand_during_wait_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'Hands closed'):self.run_case(close=True)
