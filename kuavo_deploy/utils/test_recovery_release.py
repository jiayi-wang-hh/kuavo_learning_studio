import unittest
from .recovery_release import open_before_recovery


class ReleaseTests(unittest.TestCase):
    def test_right_only_release_preserves_closed_left_and_waits_for_actual_feedback(self):
        t=[0.];state=[0.]*16;state[7]=.9;state[15]=.8;events=[];commands=[]
        config=dict(enabled=True,timeout=2.,stable_seconds=.5,open_threshold=.15,arm_drift_tolerance=.1)
        def send():
            commands.append(t[0])
            if t[0]>=.2:state[15]=0.
        opened=open_before_recovery(config,lambda:(t[0],state[:]),send,lambda:None,
            lambda dt:t.__setitem__(0,t[0]+dt),lambda:t[0],
            lambda e,**kw:events.append(kw),'fallen',hand_indices=(15,))
        self.assertTrue(opened);self.assertEqual(state[7],.9)
        self.assertGreaterEqual(t[0],.7)
        self.assertEqual(events[-1]['state'],'RIGHT_HAND_OPEN_BEFORE_RECOVERY')

    def test_closed_left_alone_does_not_trigger_right_release(self):
        state=[0.]*16;state[7]=.9
        self.assertFalse(open_before_recovery(dict(enabled=True,open_threshold=.15),lambda:(1.,state),
            lambda:self.fail('right hand already open'),lambda:None,lambda dt:None,lambda:1.,
            lambda *a,**kw:None,'fallen',hand_indices=(15,)))

    def test_right_release_repeated_stamp_or_drift_or_stop_cannot_confirm_entry(self):
        for mode,error in [('stale',TimeoutError),('drift',RuntimeError),('stop',InterruptedError)]:
            with self.subTest(mode=mode):
                t=[0.];state=[0.]*16;state[15]=.8;sent=[]
                config=dict(enabled=True,timeout=.8,stable_seconds=.3,open_threshold=.15,arm_drift_tolerance=.1)
                def send():
                    sent.append(t[0]);state[15]=0.
                    if mode=='drift':state[8]=.2
                def check():
                    if mode=='stop':raise InterruptedError('stop')
                with self.assertRaises(error):
                    open_before_recovery(config,lambda:(0. if mode=='stale' else t[0],state[:]),send,check,
                        lambda dt:t.__setitem__(0,t[0]+dt),lambda:t[0],lambda *a,**kw:None,
                        'fallen',hand_indices=(15,))
                if mode=='stop':self.assertEqual(sent,[])

    def run_case(self, respond=True, stale=False):
        time=[0.];state=[0.]*16;state[7]=.9;sent=[];events=[]
        def send():
            sent.append('hands_only')
            if respond:state[7]=state[15]=0.
        config=dict(enabled=True,timeout=1.,stable_seconds=.3,open_threshold=.15,arm_drift_tolerance=.1)
        result=open_before_recovery(config,lambda:(0. if stale else time[0],state[:]),send,lambda:None,
                  lambda dt:time.__setitem__(0,time[0]+dt),lambda:time[0],lambda e,**kw:events.append(kw),'multi')
        return result,sent,events

    def test_opens_and_waits_for_stable_feedback(self):
        opened,sent,events=self.run_case()
        self.assertTrue(opened);self.assertTrue(sent)
        self.assertEqual(events[-1]['state'],'HANDS_OPEN_BEFORE_RECOVERY')

    def test_failed_open_times_out(self):
        with self.assertRaises(TimeoutError):self.run_case(respond=False)

    def test_repeated_stamp_cannot_confirm_open(self):
        with self.assertRaises(TimeoutError):self.run_case(stale=True)

    def test_already_open_sends_nothing(self):
        c=dict(enabled=True,open_threshold=.15)
        self.assertFalse(open_before_recovery(c,lambda:(1.,[0.]*16),lambda:self.fail('sent'),
                         lambda:None,lambda t:None,lambda:1.,lambda *a,**kw:None,'front'))
