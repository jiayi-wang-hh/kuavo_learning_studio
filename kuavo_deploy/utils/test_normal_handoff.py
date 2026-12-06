import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .normal_handoff import candidates_in_episode,load_handoff

class HandoffTests(unittest.TestCase):
    def episode(self):
        rows=[]
        for i in range(50):
            s=[0.]*16;s[7]=.8 if 5<=i<12 else 0.;s[15]=.8 if i>=40 else 0.;s[8]=max(0.,min(1.,(i-15)/25))
            rows.append(dict(episode_index=0,frame_index=i,timestamp=i*.1,**{'observation.state':s}))
        return rows
    def test_left_released_then_open_hands_and_early_right_motion(self):
        result=candidates_in_episode(self.episode());self.assertTrue(result)
        for r in result:
            self.assertTrue(.08<=r['right_phase']<=.3)
            self.assertGreater(r['frame'],r['left_release_frame'])
            self.assertLess(r['frame'],r['right_close_frame'])
    def test_moving_left_or_missing_left_release_is_not_empty_anchor(self):
        for mode in ('moving','no_release'):
            rows=self.episode()
            for i,r in enumerate(rows):
                if mode=='moving':r['observation.state'][0]=i*.1
                elif i>=5:r['observation.state'][7]=.8
            self.assertFalse(candidates_in_episode(rows))
    def test_reference_review_hash_and_limits(self):
        d=dict(schema=1,stage='left_empty_right_early_approach',unit='radians',target=[0.]*14,
            review_status='accepted',source='test',representative={},review={})
        d['review']['target_sha256']=hashlib.sha256(json.dumps(d['target'],separators=(',',':')).encode()).hexdigest()
        with TemporaryDirectory() as directory:
            p=Path(directory)/'reference.json';p.write_text(json.dumps(d))
            self.assertEqual(load_handoff(p,[-1.]*14,[1.]*14)['target'],[0.]*14)
            d['target'][0]=.2;p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):load_handoff(p)
