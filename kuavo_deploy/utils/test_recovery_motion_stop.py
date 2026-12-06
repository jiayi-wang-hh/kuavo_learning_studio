import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from .skill_demo import recovery_motion_complete,recovery_exit_ready


class ReleaseStopTests(unittest.TestCase):
    def test_actual_release_stops_before_waiting_for_new_normal_votes(self):
        p=Path(__file__).resolve().parents[2]/'vlm_test/fixtures/recovery_release_regression.json'
        c=json.loads(p.read_text());r=c['release']
        cycle=SimpleNamespace(stage=r['stage'],completed_cycles=r['completed_cycles'])
        spec=dict(left_release_threshold=.15,normal_hits=3,recovery_hits=3)
        no_votes=dict(fresh=False,last=None,streak=0)
        self.assertFalse(recovery_exit_ready(cycle,r['measured_gripper'],no_votes,'right',spec))
        self.assertTrue(recovery_motion_complete(cycle,r['measured_gripper'],no_votes,'right',spec))
        self.assertLess(c['next_reclose']['wall_s']-r['wall_s'],1.)
        self.assertTrue(c['submitted_after_release'])

    def test_initial_open_or_closed_hand_does_not_latch_success(self):
        spec=dict(left_release_threshold=.15)
        for stage,n,feedback in [('waiting_for_grasp',0,0.),('grasp_observed',0,0.),('released',0,0.),('released',1,.9),('released',1,float('nan'))]:
            self.assertFalse(recovery_motion_complete(SimpleNamespace(stage=stage,completed_cycles=n),feedback,{},'front',spec))
