import unittest
from .handover_completion import RegraspCycle,visual_ready


class RegraspTests(unittest.TestCase):
    def setUp(self):
        self.c=RegraspCycle(dict(grasp_command_threshold=.5,grasp_feedback_threshold=.25,
            release_threshold=.15,grasp_stable_seconds=.3,release_stable_seconds=.5,max_observation_age=.5))
        self.t=1.

    def samples(self,command,feedback,n=7):
        for _ in range(n):
            self.t+=.1;self.c.update(command,feedback,self.t)

    def test_requires_two_real_closures_separated_by_effective_open(self):
        self.samples(0,0);self.samples(1,.7)
        self.assertEqual(self.c.confirmed_grasps,1)
        self.samples(1,.7,20);self.assertEqual(self.c.confirmed_grasps,1)
        self.samples(0,0);self.assertEqual(self.c.completed_cycles,1)
        self.samples(.8,.01);self.assertEqual(self.c.confirmed_grasps,1)
        self.c.update(1,.7,self.t);self.assertEqual(self.c.confirmed_grasps,1)
        self.samples(1,.7);self.assertEqual(self.c.confirmed_grasps,2)
        self.assertTrue(self.c.holding_valid)
        self.samples(.1,.7);self.assertFalse(self.c.holding_valid)

    def test_initial_closed_is_not_a_new_grasp(self):
        self.samples(1,.7);self.assertEqual(self.c.confirmed_grasps,0)

    def test_backward_time_clears_attempt_evidence(self):
        self.samples(0,0);self.samples(1,.7);self.c.update(1,.7,0.)
        self.assertEqual(self.c.confirmed_grasps,0)

    def test_visual_needs_three_distinct_fresh_ready_frames(self):
        s=dict(fresh=True,recent_votes=[dict(stamp_s=i,handover_ready=True) for i in range(3)])
        self.assertTrue(visual_ready(s))
        s['fresh']=False;self.assertFalse(visual_ready(s))
        s['fresh']=True;s['recent_votes'][0]['stamp_s']=2
        self.assertFalse(visual_ready(s))
