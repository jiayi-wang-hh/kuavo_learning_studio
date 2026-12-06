"""Analytical checks: static degeneracy, physical errors and episode-tail masking."""
import unittest
import numpy as np
from kuavo_server.tools.offline_action_agreement import metrics

class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.state=np.zeros(16)
        self.gt=np.zeros((50,16))

    def test_stationary_is_not_direction_agreement(self):
        result=metrics(self.gt,self.gt,self.gt,self.state,50)
        self.assertEqual(result['arms_nr_mae'],0)
        self.assertEqual(result['arms_both_stationary'],1)
        self.assertTrue(np.isnan(result['arms_nr_direction_cos']))

    def test_both_frozen_but_gt_moves(self):
        gt=self.gt.copy(); gt[:,0]=1
        result=metrics(self.gt,self.gt,gt,self.state,50)
        self.assertGreater(result['arms_normal_gt_mae'],0)
        self.assertGreater(result['arms_gt_motion_rms'],0)
        self.assertEqual(result['arms_both_stationary'],1)

    def test_opposite_direction_and_separate_gripper_units(self):
        normal=self.gt.copy(); recovery=self.gt.copy()
        normal[:,0:7]=1; recovery[:,0:7]=-1; normal[:,7]=1
        result=metrics(normal,recovery,self.gt,self.state,50)
        self.assertAlmostEqual(result['left_nr_direction_cos'],-1)
        self.assertAlmostEqual(result['left_nr_mae'],2)
        self.assertEqual(result['right_nr_mae'],0)
        self.assertEqual(result['grippers_nr_mae'],.5)

    def test_padding_excluded_but_full_prediction_retained(self):
        gt=self.gt.copy(); gt[2:]=1000
        normal=self.gt.copy(); normal[2:,0]=1
        result=metrics(normal,self.gt,gt,self.state,2)
        self.assertEqual(result['arms_normal_gt_mae'],0)
        self.assertGreater(result['arms_nr_mae'],0)
        self.assertEqual(result['arms_gt_motion_rms'],0)

    def test_reject_nonfinite(self):
        normal=self.gt.copy(); normal[0,0]=np.nan
        with self.assertRaises(ValueError): metrics(normal,self.gt,self.gt,self.state,50)

if __name__=='__main__': unittest.main()
