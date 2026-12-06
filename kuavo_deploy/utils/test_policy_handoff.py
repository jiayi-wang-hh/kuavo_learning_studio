import unittest
import numpy as np
from .policy_handoff import PolicyHandoff,validate,ARMS


class HandoffTests(unittest.TestCase):
    def config(self):return dict(enabled=True,max_joint_step=.025,ramp_steps=4,timeout=12.)

    def test_joint_ramp_holds_grippers_until_raw_target_reached(self):
        state=np.zeros(16);state[7]=.32
        raw=state.copy();raw[ARMS]=.15;raw[15]=.9
        bridge=PolicyHandoff(state,self.config(),1.);previous=state.copy();statuses=[]
        for step in range(20):
            sent,status=bridge.apply(raw,1.+step*.1);statuses.append(status)
            self.assertLessEqual(float(abs(sent[ARMS]-previous[ARMS]).max()),.025+1e-12)
            if not bridge.done:self.assertEqual(sent[[7,15]].tolist(),[.32,0.])
            if step==0:np.testing.assert_array_equal(sent,state)
            previous=sent
            if bridge.done:break
        self.assertTrue(bridge.done);np.testing.assert_array_equal(sent,raw)
        self.assertEqual(statuses[-1]['stage'],'accepted_policy')
        next_raw=raw+.4
        np.testing.assert_array_equal(bridge.apply(next_raw,20.)[0],next_raw)

    def test_nonconvergence_stops_without_forced_jump_or_close(self):
        bridge=PolicyHandoff(np.zeros(16),self.config(),1.)
        raw=np.ones(16)
        first,_=bridge.apply(raw,1.)
        np.testing.assert_array_equal(first,np.zeros(16))
        with self.assertRaises(TimeoutError):bridge.apply(raw,13.1)
        self.assertFalse(bridge.done);np.testing.assert_array_equal(bridge.previous,first)

    def test_invalid_action_never_turns_into_hold_or_normal(self):
        bridge=PolicyHandoff(np.zeros(16),self.config(),1.)
        for bad in ([0.]*15,[float('nan')]*16):
            with self.assertRaises(ValueError):bridge.apply(bad,1.)
        self.assertEqual(bridge.steps,0)
        for key,value in [('enabled','yes'),('max_joint_step',.08),('ramp_steps',0),('timeout',0.)]:
            cfg=self.config();cfg[key]=value
            with self.assertRaises(ValueError):validate(cfg)

    def test_initial_inference_latency_does_not_consume_bridge_deadline(self):
        bridge=PolicyHandoff(np.zeros(16),self.config(),1.)
        sent,_=bridge.apply(np.ones(16),30.)
        np.testing.assert_array_equal(sent,np.zeros(16))
        self.assertEqual(bridge.started,30.)
        with self.assertRaises(TimeoutError):bridge.apply(np.ones(16),42.1)

    def test_seed_uses_last_sent_command_without_tracking_error_backstep(self):
        state=np.zeros(16);state[7]=.32
        bridge=PolicyHandoff(state,self.config(),1.,previous_command=[.04]*14)
        first,_=bridge.apply(np.ones(16),1.)
        np.testing.assert_array_equal(first[ARMS],[.04]*14)
        np.testing.assert_array_equal(first[[7,15]],[.32,0.])
        self.assertEqual(bridge.command_source,'last_safety_sent_arm_command')


if __name__=='__main__':unittest.main()
