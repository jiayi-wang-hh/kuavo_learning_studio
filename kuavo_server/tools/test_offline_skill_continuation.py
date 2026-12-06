import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from kuavo_server.tools.offline_skill_continuation import (
    full_chunk_indices,end_frame_indices,annotate_anchors,distance_components,
    scores_and_gate,ranked_indices,
)

class ContinuationTests(unittest.TestCase):
    def test_chunks_never_cross_episode_end(self):
        np.testing.assert_array_equal(full_chunk_indices(55,50,10),[0])
        np.testing.assert_array_equal(full_chunk_indices(49,50,10),[])
        np.testing.assert_array_equal(end_frame_indices(3,5),[0,1,2])
        np.testing.assert_array_equal(end_frame_indices(100,5),[95,96,97,98,99])

    def test_joint_gate_cannot_hide_bad_state_with_good_action(self):
        sa=np.array([.3,.05]);sg=np.zeros(2);aa=np.array([0.,.05]);ag=np.zeros(2)
        state,action,joint,gate=scores_and_gate(sa,sg,aa,ag,.1,.2)
        self.assertEqual(ranked_indices(state,np.ones(2,bool),1)[0],1)
        self.assertEqual(ranked_indices(action,np.ones(2,bool),1)[0],0)
        np.testing.assert_array_equal(gate,[False,True])
        self.assertEqual(ranked_indices(joint,gate,1)[0],1)
        self.assertEqual(len(ranked_indices(joint,np.zeros(2,bool),5)),0)

    def test_physical_units_and_horizon(self):
        states=np.zeros((2,16),np.float32);actions=np.zeros((2,50,16),np.float32)
        states[0,:7]=2;states[1,7]=1;actions[0,5:,0]=1
        sa,sg,aa,ag=distance_components(states,actions,np.zeros(16),np.zeros((50,16)))
        self.assertAlmostEqual(sa[0],np.sqrt(2),places=5)
        self.assertAlmostEqual(sg[1],np.sqrt(.5),places=5)
        self.assertEqual(aa[0,4],0)
        self.assertAlmostEqual(aa[0,49],45/14,places=4)
        self.assertTrue(np.all(ag==0))

    def test_progress_window_is_local_to_task_anchor(self):
        state=np.zeros((200,16),np.float32);ts=np.arange(200)/10
        doc=dict(n_frames=200,cycles=[dict(cycle_index=1,anchors=[dict(id='A2',frame_index=100,timestamp_s=10.,observation_state=[0.]*16)],process_segments=[])])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'anchor.json';p.write_text(json.dumps(doc))
            phase,cycle,progress,near,aligned=annotate_anchors(p,state,ts,np.array([0,80,100,120,199]))
            self.assertTrue(aligned)
            np.testing.assert_array_equal(np.abs(near['multi'][0])<=2,[False,True,True,True,False])
            self.assertTrue(np.isinf(near['right'][0]).all())
            doc['cycles'][0]['anchors'][0]['observation_state'][0]=1;p.write_text(json.dumps(doc))
            with self.assertRaises(ValueError): annotate_anchors(p,state,ts,np.array([100]))

    def test_stable_ranking_and_nonfinite_rejection(self):
        np.testing.assert_array_equal(ranked_indices(np.array([1.,1.,2.]),np.ones(3,bool),2),[0,1])
        action=np.zeros((1,50,16));action[0,0,0]=np.nan
        with self.assertRaises(ValueError): distance_components(np.zeros((1,16)),action,np.zeros(16),np.zeros((50,16)))

if __name__=='__main__': unittest.main()
