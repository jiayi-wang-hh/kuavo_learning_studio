"""CPU-only baseline motion, bag selection and measured-frame mapping tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from .bag_initial_entry import choose_bag, enter, load_reference


class BaselineTests(unittest.TestCase):
    def test_fixed_explicit_bag_and_directory_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a.bag',Path(d)/'z.bag'
            a.touch();b.touch()
            self.assertEqual(choose_bag(b),b)
            with self.assertRaises(ValueError):choose_bag(d)

    def test_measured_first_frame_both_arms(self):
        message=SimpleNamespace(_type='kuavo_msgs/sensorsData',joint_data=SimpleNamespace(joint_q=[.1]*28))
        bag=SimpleNamespace(read_messages=lambda **kw:iter([('/sensors',message,SimpleNamespace(to_sec=lambda:12.))]))
        from unittest.mock import MagicMock
        factory=MagicMock();factory.return_value.__enter__.return_value=bag
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.bag';p.touch()
            with patch.dict('sys.modules',{'rosbag':SimpleNamespace(Bag=factory)}):
                r=load_reference(p,'/sensors',[[12,19],[19,26]],[-2]*14,[2]*14)
            self.assertEqual(r['target'],[.1]*14)
            self.assertEqual(r['bag_time_s'],12.)

    def run_motion(self,skill='front',hand=0,target=.1,arrive=True):
        state=[0.]*16;state[7]=hand;calls=[];events=[]
        config=dict(open_threshold=.15,max_transition_delta=2.,motion={'arrival_tolerance':.04})
        def move(side,q):
            calls.append(side)
            if arrive:
                start=0 if side=='left' else 8;state[start:start+7]=q
        enter(skill,{'target':[target]*14},config,lambda:(1.,state[:]),move,lambda e,**kw:events.append(kw))
        return calls,events

    def test_both_arms_direct_and_skill_order(self):
        self.assertEqual(self.run_motion()[0],['left','right'])
        self.assertEqual(self.run_motion('right')[0],['right','left'])
        self.assertEqual(self.run_motion('multi')[1][-1]['state'],'BAG_INITIAL_READY')

    def test_holding_parcel_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'both hands open'):self.run_motion(hand=.9)

    def test_displacement_bound_and_arrival(self):
        with self.assertRaisesRegex(RuntimeError,'displacement'):self.run_motion(target=3.)
        with self.assertRaisesRegex(RuntimeError,'not reached'):self.run_motion(arrive=False)

if __name__=='__main__':unittest.main()


class CombinedToleranceTests(unittest.TestCase):
    def test_only_final_combined_pose_accepts_small_drift(self):
        for drift,accepted in ((.05,True),(.07,False)):
            with self.subTest(drift=drift):
                state=[0.]*16;events=[]
                config=dict(open_threshold=.15,max_transition_delta=2.,bag_initial_final_tolerance=.06,
                            motion={'arrival_tolerance':.04})
                def move(side,q):
                    start=0 if side=='left' else 8
                    state[start:start+7]=q
                    if side=='right':state[0]+=(drift)
                call=lambda:enter('multi',{'target':[.1]*14},config,lambda:(1.,state[:]),move,
                                  lambda e,**kw:events.append((e,kw)))
                if accepted:call()
                else:
                    with self.assertRaisesRegex(RuntimeError,'left_joint_1'):call()
                feedback=next(kw for e,kw in events if e=='bag_initial_final_feedback')
                self.assertAlmostEqual(feedback['max_error_rad'],drift)
                self.assertEqual(config['motion']['arrival_tolerance'],.04)

    def test_exit_reference_uses_last_command_degrees_not_sensor_frame(self):
        import math
        from unittest.mock import MagicMock
        from .bag_initial_entry import load_last_command
        bag=SimpleNamespace(read_messages=lambda **kw:iter([
            ('/kuavo_arm_traj',SimpleNamespace(position=[10.]*14),SimpleNamespace(to_sec=lambda:1.)),
            ('/kuavo_arm_traj',SimpleNamespace(position=[30.]*14),SimpleNamespace(to_sec=lambda:2.))]))
        factory=MagicMock();factory.return_value.__enter__.return_value=bag
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'start.bag';path.touch()
            with patch.dict('sys.modules',{'rosbag':SimpleNamespace(Bag=factory)}):
                result=load_last_command(path,[-2.]*14,[2.]*14)
                self.assertEqual(result['target'],[math.radians(30.)]*14)
                self.assertEqual(result['bag_time_s'],2.)
                with self.assertRaises(ValueError):load_last_command(path,[-.1]*14,[.1]*14)
