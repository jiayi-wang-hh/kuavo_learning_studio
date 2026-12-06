import unittest
from .multi_completion import MultiCompletion


class CompletionTests(unittest.TestCase):
    def gate(self):
        return MultiCompletion(dict(pose_tolerance=.1,stable_seconds=.5,stationary_delta=.025,
                max_speed=.05,max_sample_gap=.3,open_threshold=.15),[{'q':[0.]*7,'episode':5}])

    def test_release_at_supply_position_cannot_exit(self):
        g=self.gate();q=[.8]*7+[0.]*9
        for i in range(20):self.assertFalse(g.update(i*.1,q,True))

    def test_only_stable_withdrawn_pose_after_release_completes(self):
        g=self.gate();q=[0.]*16
        for i in range(10):self.assertFalse(g.update(i*.1,q,False))
        for i in range(6):r=g.update(1+i*.1,q,True)
        self.assertTrue(r)
        q[0]=.3;self.assertFalse(g.update(1.6,q,True))

    def test_repeated_feedback_and_gap_do_not_accumulate_stability(self):
        g=self.gate();q=[0.]*16
        for _ in range(30):self.assertFalse(g.update(1.,q,True))
        self.assertFalse(g.update(2.,q,True))

    def test_moving_through_endpoint_is_not_complete(self):
        g=self.gate()
        for i in range(6):
            q=[0.]*16;q[0]=-.08+i*.03
            self.assertFalse(g.update(1+i*.1,q,True))


class DeadlineTests(unittest.TestCase):
    def test_starts_only_after_release_and_normal_and_survives_brief_stale_gap(self):
        from .multi_completion import WithdrawalDeadline
        d=WithdrawalDeadline(5.)
        self.assertFalse(d.due(0.,False,True,True))
        self.assertFalse(d.due(1.,True,True,True))
        self.assertFalse(d.due(4.,True,False,False))
        self.assertTrue(d.due(6.,True,True,True))

    def test_fresh_failure_does_not_reset_latched_deadline(self):
        from .multi_completion import WithdrawalDeadline
        d=WithdrawalDeadline(3.);d.due(1.,True,True,True)
        self.assertFalse(d.due(2.,True,True,False))
        self.assertTrue(d.due(4.,True,True,False))

    def test_regrasp_resets_deadline(self):
        from .multi_completion import WithdrawalDeadline
        d=WithdrawalDeadline(3.);d.due(1.,True,True,True)
        self.assertFalse(d.due(4.,False,True,False))
        self.assertFalse(d.due(5.,True,True,True))

    def test_two_of_three_requires_distinct_fresh_frames(self):
        from .multi_completion import normal_two_of_three
        s=dict(fresh=True,recent_votes=[dict(skill=k,stamp_s=i) for i,k in enumerate(['normal','multi','normal'])])
        self.assertTrue(normal_two_of_three(s))
        s['fresh']=False;self.assertFalse(normal_two_of_three(s))
        s['fresh']=True;s['recent_votes'][2]['stamp_s']=0
        self.assertFalse(normal_two_of_three(s))
