import unittest
from kuavo_deploy.utils.a2_gate import A2ProgressGate
from kuavo_deploy.utils.test_skill_demo import VoteTests


def spec():
    c=VoteTests.cycle_spec();c.update(release_threshold=.15,grasp_command_threshold=.5,grasp_feedback_threshold=.25)
    return c


def cycle(g,offset=0):
    for t,cmd,fb in [(0,0,0),(.1,.9,.4),(.41,.9,.4),(.5,0,0),(.8,0,0),(1.01,0,0)]:
        g.observe(offset+t,fb,cmd)


class A2Tests(unittest.TestCase):
    def test_baseline_release_proxy_without_any_progress_predictions(self):
        c=spec();c['require_progress']=False
        g=A2ProgressGate(c)
        for i in range(10):g.observe(i*.1,0,0)
        self.assertFalse(g.enabled)
        cycle(g,2.)
        self.assertTrue(g.enabled)
        g.observe(3.2,.4,.9)
        self.assertFalse(g.enabled)

    def test_progress_alone_does_not_mean_a2(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P3',stamp=0.))
        for i in range(20):g.observe(i*.1,0,0)
        self.assertFalse(g.enabled)

    def test_gripper_cycle_without_post_pick_progress_stays_closed(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P1',stamp=0.));cycle(g)
        self.assertFalse(g.enabled)
        g.progress(dict(process='P2',stamp=.4));self.assertTrue(g.enabled);self.assertTrue(g.pending)

    def test_post_a2_only_after_measured_release(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P2',stamp=0.))
        g.observe(0,0,0);g.observe(.1,.4,.9);g.observe(.41,.4,.9)
        self.assertFalse(g.enabled)
        g.observe(.5,0,0);g.observe(.8,0,0);self.assertFalse(g.enabled)
        g.observe(1.01,0,0);self.assertTrue(g.enabled)

    def test_new_p1_closes_gate_and_cannot_reuse_previous_release(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P2',stamp=0.));cycle(g)
        self.assertTrue(g.enabled)
        g.progress(dict(process='P1',stamp=1.2));self.assertFalse(g.enabled)
        g.progress(dict(process='P2',stamp=1.3));self.assertFalse(g.enabled)
        cycle(g,2.);self.assertTrue(g.enabled)

    def test_new_left_grasp_closes_gate_before_delayed_p1(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P2',stamp=0.));cycle(g)
        g.observe(1.2,.4,.9);self.assertFalse(g.enabled)
        g.observe(1.51,.4,.9);g.observe(1.6,0,0);g.observe(1.9,0,0);g.observe(2.11,0,0)
        self.assertFalse(g.enabled)
        g.progress(dict(process='P2',stamp=1.4));self.assertTrue(g.enabled)

    def test_late_p1_prediction_replays_only_its_own_cycle(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P2',stamp=0.));cycle(g)
        g.observe(2.,0,0);g.observe(2.1,.4,.9);g.observe(2.41,.4,.9)
        g.progress(dict(process='P1',stamp=2.))
        g.progress(dict(process='P2',stamp=2.2));self.assertFalse(g.enabled)
        g.observe(2.5,0,0);g.observe(2.8,0,0);g.observe(3.01,0,0)
        self.assertTrue(g.enabled)

    def test_same_feedback_packet_cannot_finish_normal_release(self):
        g=A2ProgressGate(spec());g.progress(dict(process='P2',stamp=0.))
        g.observe(0,0,0);g.observe(.1,.4,.9);g.observe(.41,.4,.9);g.observe(.5,0,0)
        for _ in range(100):g.observe(.5,0,0)
        self.assertFalse(g.enabled)


if __name__=='__main__':unittest.main()
