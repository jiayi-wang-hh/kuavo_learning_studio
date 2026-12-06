from types import SimpleNamespace
import unittest
from .transition_safety import MultiOpenGate,scene_after_boundary,no_grasp_decision,validate

class TransitionTests(unittest.TestCase):
    def scene(self,label='normal',stamp=4.,hits=3):
        return dict(fresh=True,last=dict(skill=label,stamp_s=stamp),streak=hits,recent_votes=[dict(skill=label,stamp_s=stamp+x*.1) for x in range(3)])
    def config(self):return dict(enabled=True,scene_timeout=12.,multi_open_stable_seconds=.5,cancel_no_target_after_seconds=15.,no_grasp_timeout_seconds=30.,max_entry_reselections=2)
    def test_frames_before_release_are_not_multi_votes(self):
        g=MultiOpenGate(.5);s=[0.]*16
        g.observe(1.,s,None);g.observe(1.4,s,None)
        self.assertFalse(g.filter(self.scene('multi',1.4))['fresh'])
        g.observe(1.6,s,None)
        self.assertFalse(g.filter(self.scene('multi',1.5))['fresh'])
        self.assertEqual(len(g.filter(self.scene('multi',1.7))['recent_votes']),3)
    def test_close_command_and_feedback_reset_gate(self):
        for channel in ('command','feedback'):
            g=MultiOpenGate(.5);s=[0.]*16;g.observe(1.,s,None);g.observe(1.4,s,None)
            command=[0.]*16
            if channel=='command':command[15]=1.
            else:s[7]=1.
            g.observe(1.6,s,command);self.assertIsNone(g.since)
    def test_timestamp_gaps_do_not_accumulate_open_time(self):
        g=MultiOpenGate(.5);s=[0.]*16;g.observe(1.,s,None);g.observe(4.,s,None)
        self.assertFalse(g.filter(self.scene('multi',4.))['fresh'])
    def test_stopped_scene_must_be_fresh_and_after_boundary(self):
        self.assertIsNone(scene_after_boundary(self.scene(stamp=2.),2.,3,3))
        self.assertEqual(scene_after_boundary(self.scene(stamp=3.),2.,3,3),'normal')
        self.assertIsNone(scene_after_boundary(self.scene(stamp=3.,hits=2),2.,3,3))
    def test_no_grasp_cancellation_is_not_success_and_never_during_grasp(self):
        c=SimpleNamespace(stage='waiting_for_grasp',completed_cycles=0);s=[0.]*16;cfg=self.config()
        self.assertIsNone(no_grasp_decision(c,10.,s,s,self.scene(),cfg,3,3))
        self.assertEqual(no_grasp_decision(c,16.,s,s,self.scene(),cfg,3,3),'normal')
        self.assertEqual(no_grasp_decision(c,31.,s,s,self.scene('multi'),cfg,3,3),'stop')
        c.stage='grasp_observed';self.assertIsNone(no_grasp_decision(c,31.,s,s,self.scene(),cfg,3,3))
    def test_closed_hands_do_not_cancel_into_normal(self):
        s=[0.]*16;s[7]=1.;c=SimpleNamespace(stage='waiting_for_grasp',completed_cycles=0)
        self.assertIsNone(no_grasp_decision(c,16.,s,s,self.scene(),self.config(),3,3))
    def test_bad_watchdog_order_rejected(self):
        cfg=self.config();cfg['no_grasp_timeout_seconds']=10.
        with self.assertRaises(ValueError):validate(cfg)

    def test_policy_polling_delay_does_not_reset_continuous_sensor_history(self):
        g=MultiOpenGate(.5);state=[0.]*16
        g.observe(1.,state,None,[(1.,[0.,0.])])
        # Model takes 0.7 sec, while ROS receives uninterrupted open feedback.
        history=[(1.+i*.1,[0.,0.]) for i in range(8)]
        g.observe(1.7,state,None,feedback_history=history)
        self.assertEqual(g.since,1.)
        self.assertTrue(g.filter(self.scene('multi',1.8))['fresh'])

    def test_real_closure_inside_inference_gap_resets_epoch(self):
        g=MultiOpenGate(.5);state=[0.]*16;g.observe(1.,state,None,[(1.,[0.,0.])])
        history=[(1.,[0.,0.]),(1.2,[0.,1.]),(1.3,[0.,0.]),(1.5,[0.,0.]),(1.7,[0.,0.])]
        g.observe(1.7,state,None,feedback_history=history)
        self.assertAlmostEqual(g.since,1.3)
        self.assertFalse(g.filter(self.scene('multi',1.8))['fresh'])

    def test_real_sensor_dropout_resets_even_with_current_open_feedback(self):
        g=MultiOpenGate(.5);state=[0.]*16;g.observe(1.,state,None,[(1.,[0.,0.])])
        g.observe(2.,state,None,[(1.,[0.,0.]),(2.,[0.,0.])])
        self.assertEqual(g.since,2.)
        self.assertFalse(g.filter(self.scene('multi',2.1))['fresh'])
