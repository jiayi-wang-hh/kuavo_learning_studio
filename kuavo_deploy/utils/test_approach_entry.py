import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from .approach_entry import approach_window, summarize, load_reference

class ApproachTests(unittest.TestCase):
    def episode(self,ep=0,dt=.1):
        rows=[]
        for i in range(40):
            state=[0.]*16;state[0]=min(i/30,1.)
            if i>=32:state[7]=.7
            rows.append(dict(episode_index=ep,frame_index=i,timestamp=i*dt,**{'observation.state':state}))
        return rows
    def test_arc_phase_independent_of_elapsed_time(self):
        fast,bounds=approach_window(self.episode(dt=.1),'multi')
        slow,_=approach_window(self.episode(dt=.7),'multi')
        self.assertEqual([r['frame_index'] for r in fast],[r['frame_index'] for r in slow])
        self.assertTrue(all(.3<=r['approach_phase']<=.5 for r in fast))
        self.assertTrue(all(r['frame_index']<bounds['closing_frame'] for r in fast))
    def test_right_uses_right_motion_and_hand(self):
        rows=self.episode()
        for r in rows:
            s=r['observation.state'];s[8],s[0]=s[0],0.;s[15],s[7]=s[7],0.
        selected,_=approach_window(rows,'right');self.assertTrue(selected)
        with self.assertRaises(ValueError):approach_window(rows,'multi')
    def test_no_closure_or_no_approach_refuses(self):
        for kind in ('closure','motion'):
            rows=self.episode()
            for r in rows:r['observation.state'][7 if kind=='closure' else 0]=0.
            with self.assertRaises(ValueError):approach_window(rows,'front')
    def test_each_episode_equal_and_target_is_measured(self):
        def row(ep,value):
            s=[0.]*16;s[0]=value
            return dict(episode_index=ep,frame_index=0,timestamp=0.,approach_phase=.4,**{'observation.state':s})
        result=summarize({0:[row(0,0.)]*100,1:[row(1,2.)]},'multi')
        self.assertAlmostEqual(result['mean'][0],1.)
        self.assertIn(result['target'][0],(0.,2.))
    def test_load_refuses_pending_modified_or_out_of_limits(self):
        data=dict(schema=1,skill='front',unit='radians',target=[0.]*14,review_status='pending',source='test',representative={},episode_count=8,center_to_target_l2_rad=0.)
        with TemporaryDirectory() as d:
            p=Path(d)/'ref.json'
            def save():p.write_text(json.dumps(data))
            save()
            with self.assertRaises(ValueError):load_reference(p,'front',[-1]*14,[1]*14)
            data['review_status']='accepted';data['review']={'target_sha256':hashlib.sha256(json.dumps(data['target'],separators=(',',':')).encode()).hexdigest()};save()
            self.assertEqual(load_reference(p,'front',[-1]*14,[1]*14)['target'],[0.]*14)
            data['target'][0]=.1;save()
            with self.assertRaises(ValueError):load_reference(p,'front',[-1]*14,[1]*14)
