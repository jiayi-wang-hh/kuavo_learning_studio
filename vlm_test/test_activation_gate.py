import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from vlm_test.activation_gate import ActivationLease,read_activation,activation_rejection


class ActivationTests(unittest.TestCase):
    def test_standalone_has_no_a2_dependency(self):
        self.assertIsNone(activation_rejection(read_activation(),10.,0))

    def test_closed_missing_corrupt_and_expired_never_allow_inference(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'gate.json'
            self.assertIsNotNone(activation_rejection(read_activation(p,100.)))
            p.write_text('{broken')
            self.assertIsNotNone(activation_rejection(read_activation(p,100.)))
            lease=ActivationLease(p);lease.update(False,0.,100.,force=True)
            self.assertEqual(activation_rejection(read_activation(p,101.)),'waiting_for_a2')
            lease.update(True,10.,102.)
            self.assertEqual(activation_rejection(read_activation(p,123.)),'activation_lease_expired')

    def test_pre_a2_frames_and_previous_cycle_results_are_rejected(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'gate.json';lease=ActivationLease(p)
            lease.update(False,0.,100.,True);lease.update(True,10.,101.)
            g=read_activation(p,102.)
            self.assertIsNone(activation_rejection(g,10.1,g['generation']))
            self.assertEqual(activation_rejection(g,9.9,g['generation']),'frame_before_a2')
            generation=g['generation']
            lease.update(False,11.,103.);lease.update(True,12.,104.)
            self.assertEqual(activation_rejection(read_activation(p,105.),12.1,generation),'activation_generation_changed')

    def test_closed_gate_rejects_actual_classify_before_model_call(self):
        from vlm_test.passive_vlm_monitor import classify,ExpiredInput
        from vlm_test.test_passive_vlm_monitor import packet
        from types import SimpleNamespace
        calls=[]
        def check(p):
            reason=activation_rejection(dict(enabled=False,reason='waiting_for_a2'),p.stamp_s)
            if reason:raise ExpiredInput(reason)
        with TemporaryDirectory() as tmp:
            row=classify(SimpleNamespace(generate_raw=lambda *a,**k:calls.append(1)),packet(),
                         'test',Path(tmp),640,check,lambda:100.)
        self.assertEqual(row['status'],'stale_before_inference')
        self.assertEqual(row['error'],'waiting_for_a2');self.assertFalse(calls)

    def test_heartbeat_renews_lease_without_new_generation(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'gate.json';lease=ActivationLease(p);lease.update(True,10.,100.)
            generation=read_activation(p,101.)['generation'];lease.update(True,10.,110.)
            self.assertEqual(read_activation(p,125.)['generation'],generation)
            self.assertTrue(read_activation(p,125.)['enabled'])


if __name__=='__main__':unittest.main()
