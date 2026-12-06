import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from .handover_entry_distribution import fit,candidates,validate,build,spatial_representatives,project_pool
from .precontact_entry import selection_image,selection_prompt,select_live,overlay

ROOT=Path(__file__).resolve().parents[2]


class DistributionTests(unittest.TestCase):
    def bank(self):return json.loads((ROOT/'configs/deploy/precontact_entry/handover_fallen.json').read_text())
    def options(self):return dict(banks={'fallen':str(ROOT/'configs/deploy/precontact_entry/handover_fallen.json')},
        camera_file=str(ROOT/'configs/deploy/precontact_entry/camera.json'),
        urdf='/home/kuavo/jiayi/kuavo-ros-opensource/src/kuavo_assets/models/biped_s49/urdf/biped_s49.urdf')

    def test_episode_equal_weight_not_frame_weight_and_correlations_retained(self):
        q=np.array([[0.]*14]*10+[[1.]*14])
        result=fit(q,[0]*10+[1])
        np.testing.assert_allclose(result['mu'],[.5]*14)
        self.assertGreater(result['covariance'][0][1],.2)
        self.assertGreater(float(np.linalg.eigvalsh(result['covariance']).min()),0.)

    def test_all_30_annotations_source_hashes_and_numerical_recipe_verified(self):
        bank=self.bank();validate(bank)
        rebuilt=build(bank['dataset'],bank['review_file'])
        self.assertEqual(rebuilt,bank)
        self.assertEqual(bank['episode_count'],30);self.assertEqual(bank['total_selected'],577)
        self.assertEqual(bank['selected_frames']['29'],[0,1])
        for key in ('mu','covariance'):
            changed=json.loads(json.dumps(bank))
            if key=='mu':changed[key][0]+=.001
            else:changed[key][0][0]+=.001
            with self.assertRaises(ValueError):validate(changed)
        changed=json.loads(json.dumps(bank));changed['sources'][0]['sha256']='modified'
        with self.assertRaises(ValueError):validate(changed)

    def test_five_deterministic_bounded_correlated_candidates(self):
        bank=self.bank();options=self.options()
        camera=json.loads(Path(options['camera_file']).read_text())
        a=candidates(bank,options['urdf'],[-3.]*14,[3.]*14,camera)
        b=candidates(bank,options['urdf'],[-3.]*14,[3.]*14,camera)
        self.assertEqual(a['candidates'],b['candidates'])
        self.assertEqual([r['id'] for r in a['candidates']],list('ABCDE'))
        self.assertEqual(a['candidate_spacing']['eligible_pool_size'],256)
        self.assertGreaterEqual(a['candidate_spacing']['min_distance_m'],.04)
        self.assertGreaterEqual(a['candidate_spacing']['min_projection_pixels'],18.)
        self.assertEqual(len({r['spatial_cluster'] for r in a['candidates']}),5)
        _,visible,projection=overlay(Image.new('RGB',(848,480)),a,camera,options['urdf'],[-3.]*14,[3.]*14)
        self.assertEqual(list(visible),list('ABCDE'))
        for row,point in zip(a['candidates'],projection):
            np.testing.assert_allclose(row['projection_pixel'],point['pixel'])
        inverse=np.linalg.inv(bank['covariance'])
        for row in a['candidates']:
            d=np.asarray(row['target'])-bank['mu']
            self.assertLessEqual(float(d@inverse@d),bank['delta95_mahal_sq']+1e-10)
            self.assertGreaterEqual(row['left_xyz'][2],.1)
            self.assertGreaterEqual(row['right_xyz'][2],.15)
        with self.assertRaises(ValueError):candidates(bank,options['urdf'],[0.]*14,[.001]*14)

    def test_spatial_selection_keeps_whole_original_targets_and_rejects_projection_overlap(self):
        rows=[dict(target=[float(i)]*14,right_xyz=[i*.08,0.,.2],mahal_sq=float(i),
                   projection_pixel=[i*30.,50.]) for i in range(8)]
        selected,audit=spatial_representatives(rows,5,.04,18.)
        self.assertGreaterEqual(audit['min_distance_m'],.04)
        self.assertGreaterEqual(audit['min_projection_pixels'],18.)
        for row in selected:self.assertEqual(row['target'],rows[row['pool_index']]['target'])
        for row in rows:row['projection_pixel']=[50.,50.]
        with self.assertRaisesRegex(ValueError,'spatially separated'):spatial_representatives(rows,5,.04,18.)
        for row in rows:row['right_xyz']=[0.,0.,.2]
        with self.assertRaisesRegex(ValueError,'distinct'):spatial_representatives(rows,5,.04)

    def test_projection_pool_removes_behind_camera_and_out_of_image_before_clustering(self):
        camera=dict(base_from_color=np.eye(4).tolist(),width=100,height=100,
                    K=[50,0,50,0,50,50,0,0,1],D=[0]*5)
        rows=[dict(right_xyz=p,target=[float(i)]*14) for i,p in enumerate([[0.,0.,1.],[0.,0.,-1.],[5.,0.,1.]])]
        kept=project_pool(rows,camera)
        self.assertEqual(len(kept),1);self.assertEqual(kept[0]['target'],rows[0]['target'])
        self.assertEqual(kept[0]['projection_pixel'],[50.,50.])

    def test_selection_current_image_only_heights_not_historical_montage_or_motion_ranking(self):
        bank=candidates(self.bank(),self.options()['urdf'],[-3.]*14,[3.]*14)
        visible={r['id']:r for r in bank['candidates']};image=Image.new('RGB',(848,480))
        self.assertIs(selection_image(image,visible,'fallen'),image)
        prompt=selection_prompt('fallen',visible,{})
        self.assertIn('DOT',prompt);self.assertIn('heights',prompt)
        self.assertNotIn('BOTTOM',prompt);self.assertNotIn('prefer smaller motion',prompt)
        self.assertIn(','.join('ABCDE'),prompt)

    def test_live_selection_audits_exact_generated_pose_and_keeps_frame_freshness_contract(self):
        for output in ('D','X','normal'):
            with self.subTest(output=output),TemporaryDirectory() as tmp:
                events=[];calls=[]
                audit=SimpleNamespace(directory=Path(tmp),emit=lambda e,**kw:events.append((e,kw)))
                def generate(image,prompt,**kwargs):
                    calls.append(image.size);return output,{}
                args=('fallen',self.options(),SimpleNamespace(generate_raw=generate),lambda:(Image.new('RGB',(848,480)),1.),
                      lambda:None,lambda t:None,lambda:1.,lambda:1.,audit,[-3.]*14,[3.]*14)
                if output=='D':
                    result=select_live(*args)
                    rows=next(kw['candidates'] for e,kw in events if e=='entry_distribution_candidates')
                    spacing=next(kw['spacing'] for e,kw in events if e=='entry_distribution_candidates')
                    self.assertGreaterEqual(spacing['min_projection_pixels'],18.)
                    self.assertEqual(result['target'],rows[3]['target'])
                    self.assertIn('distribution',result['source'])
                else:
                    with self.assertRaises(ValueError):select_live(*args)
                    self.assertFalse(any(e=='entry_visual_selected' for e,kw in events))
                self.assertEqual(calls,[(848,480)])


if __name__=='__main__':unittest.main()
