import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from .precontact_entry import choose, overlay, validate_options, select_live

class EntryTests(unittest.TestCase):
    def test_fallen_candidate_filter_allows_left_closure_but_package_still_rejects(self):
        from .precontact_entry import feasible_candidates
        cfg=dict(open_threshold=.15,max_transition_delta=2.,motion=dict(duration=1.,max_velocity=.4,max_acceleration=.8))
        state=[0.]*16;state[7]=.32
        bank=self.bank();bank['skill']='fallen'
        eligible,_=feasible_candidates(bank,state,cfg)
        self.assertEqual(len(eligible['candidates']),2)
        with self.assertRaises(ValueError):feasible_candidates(self.bank(),state,cfg)
        state[15]=.32
        with self.assertRaisesRegex(RuntimeError,'right hand open'):feasible_candidates(bank,state,cfg)

    def fallen_fixture(self, directory):
        import hashlib
        p=Path(directory)/'reference.png';Image.new('RGB',(848,480)).save(p)
        bank=self.bank();bank['skill']='fallen';bank['dataset']='fake_dataset'
        for row in bank['candidates']:
            row.update(reference_image=str(p),reference_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        return bank

    def test_fallen_projects_right_arm_and_preserves_overlapping_orientation_choices(self):
        bank=self.bank();bank['skill']='fallen'
        with patch('kuavo_deploy.utils.precontact_entry.fk_positions',return_value=([0,0,1],[.4,0,1])):
            _,visible,points=overlay(Image.new('RGB',(100,100)),bank,self.calibration(),'unused',[-1]*14,[1]*14)
        self.assertEqual(list(visible),['A','B'])
        self.assertEqual(points[0]['pixel'],[70.,50.])
        self.assertNotEqual(points[0]['label_pixel'],points[1]['label_pixel'])

    def test_fallen_motion_scores_use_right_operating_arm(self):
        from .precontact_entry import feasible_candidates,operating_arm
        bank=self.bank();bank['skill']='fallen';bank['candidates'][0]['target']=[0.]*7+[.2]*7
        cfg=dict(open_threshold=.15,max_transition_delta=2.,motion=dict(duration=1.,max_velocity=.4,max_acceleration=.8))
        _,metrics=feasible_candidates(bank,[0.]*16,cfg)
        self.assertEqual(metrics['A']['other_arm_l2_rad'],0.)
        self.assertGreater(metrics['A']['operating_arm_l2_rad'],0.)
        self.assertEqual(operating_arm('fallen'),'right')
        with self.assertRaises(ValueError):operating_arm('unknown')

    def test_fallen_selection_uses_current_panel_and_references_and_never_falls_back(self):
        from types import SimpleNamespace
        from .precontact_entry import selection_prompt
        for raw in ('B\n','X','normal','B explanation'):
            with self.subTest(raw=raw),TemporaryDirectory() as d:
                bank=self.fallen_fixture(d);p=Path(d)/'bank.json';p.write_text(json.dumps(bank))
                camera=Path(d)/'camera.json';camera.write_text(json.dumps(self.calibration()))
                calls=[];events=[]
                def generate(image,prompt,**kwargs):
                    calls.append((image.size,prompt,kwargs));return raw,{}
                audit=SimpleNamespace(directory=Path(d),emit=lambda event,**kw:events.append((event,kw)))
                options=dict(banks={'fallen':str(p)},camera_file=str(camera),urdf='unused')
                with patch('kuavo_deploy.utils.precontact_entry.fk_positions',return_value=([0,0,1],[.4,0,1])):
                    args=('fallen',options,SimpleNamespace(generate_raw=generate),lambda:(Image.new('RGB',(100,100)),1.),lambda:None,lambda t:None,lambda:1.,lambda:1.,audit,[-1]*14,[1]*14)
                    if raw=='B\n':
                        selected=select_live(*args)
                        self.assertEqual(selected['candidate']['id'],'B')
                        self.assertEqual(selected['target'],bank['candidates'][1]['target'])
                    else:
                        with self.assertRaises(ValueError):select_live(*args)
                        self.assertFalse([e for e,kw in events if e=='entry_visual_selected'])
                self.assertGreater(calls[0][0][1],100)
                self.assertIn('ONLY CURRENT',calls[0][1]);self.assertIn('RIGHT',calls[0][1])
                self.assertNotIn('parcel',calls[0][1]);self.assertEqual(calls[0][2]['max_new_tokens'],1)
        self.assertIn('parcel',selection_prompt('multi',{'A':{}},{}))

    def test_fallen_stale_auxiliary_result_is_not_an_entry(self):
        from types import SimpleNamespace
        with TemporaryDirectory() as d:
            bank=self.fallen_fixture(d);p=Path(d)/'bank.json';p.write_text(json.dumps(bank))
            camera=Path(d)/'camera.json';camera.write_text(json.dumps(self.calibration()))
            times=iter([0.,0.,.1,.5]);events=[]
            options=dict(banks={'fallen':str(p)},camera_file=str(camera),urdf='unused',selection_timeout=.4,max_selection_image_age=1.)
            audit=SimpleNamespace(directory=Path(d),emit=lambda event,**kw:events.append(event))
            with patch('kuavo_deploy.utils.precontact_entry.fk_positions',return_value=([0,0,1],[.4,0,1])):
                with self.assertRaises(TimeoutError):select_live('fallen',options,SimpleNamespace(generate_raw=lambda *a,**kw:('A',{})),lambda:(Image.new('RGB',(100,100)),1.),lambda:None,lambda t:None,lambda:next(times),lambda:10.,audit,[-1]*14,[1]*14)
            self.assertIn('entry_selection_stale',events)
            self.assertNotIn('entry_visual_selected',events)

    def test_real_fallen_bank_is_reviewed_and_source_tampering_refused(self):
        from .skill_demo import ROOT
        options=dict(require_visual_review=True,camera_file=str(ROOT/'configs/deploy/precontact_entry/camera.json'),
            urdf='/home/kuavo/jiayi/kuavo-ros-opensource/src/kuavo_assets/models/biped_s49/urdf/biped_s49.urdf',
            banks={'fallen':str(ROOT/'configs/deploy/precontact_entry/handover_fallen.json')})
        validate_options(options,{'fallen'})
        with self.assertRaises(ValueError):validate_options(options,{'front','multi','right'})
        with TemporaryDirectory() as d:
            bank=json.loads(Path(options['banks']['fallen']).read_text())
            bank['mu'][0]+=.01
            p=Path(d)/'bank.json';p.write_text(json.dumps(bank));options['banks']['fallen']=str(p)
            with self.assertRaises(ValueError):validate_options(options,{'fallen'})

    def test_strict_choice_no_fallback(self):
        row={'target':[0.]*14};self.assertIs(choose('A',{'A':row}),row)
        for raw in ('X',' A','A\n','normal','NONE','{"choice":"A"}',None):
            with self.assertRaises(ValueError):choose(raw,{'A':row})
    def calibration(self):
        return dict(width=100,height=100,base_from_color=np.eye(4).tolist(),K=[50,0,50,0,50,50,0,0,1],D=[0]*5)
    def bank(self):
        return dict(skill='multi',candidates=[dict(id='A',target=[0.]*14),dict(id='B',target=[.1]*14)])
    def test_projection_preserves_original_joint_row_and_filters_overlap(self):
        bank=self.bank()
        with patch('kuavo_deploy.utils.precontact_entry.fk_positions',return_value=([0,0,1],[0,0,1])):
            _,visible,p=overlay(Image.new('RGB',(100,100)),bank,self.calibration(),'unused',[-1]*14,[1]*14)
        self.assertEqual(list(visible),['A']);self.assertIs(visible['A'],bank['candidates'][0]);self.assertEqual(p[0]['pixel'],[50.,50.])
    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):overlay(Image.new('RGB',(200,100)),self.bank(),self.calibration(),'unused',[-1]*14,[1]*14)
    def test_no_visible_target_refuses(self):
        with patch('kuavo_deploy.utils.precontact_entry.fk_positions',return_value=([0,0,-1],[0,0,-1])):
            with self.assertRaises(ValueError):overlay(Image.new('RGB',(100,100)),self.bank(),self.calibration(),'unused',[-1]*14,[1]*14)
    def test_invalid_model_choice_does_not_return_target(self):
        from types import SimpleNamespace
        with TemporaryDirectory() as d:
            bank=Path(d)/'bank.json';bank.write_text(json.dumps(self.bank()))
            camera=Path(d)/'camera.json';camera.write_text(json.dumps(self.calibration()))
            options=dict(banks={'multi':str(bank)},camera_file=str(camera),urdf='unused')
            client=SimpleNamespace(generate_raw=lambda *a,**kw:('normal',{}))
            audit=SimpleNamespace(directory=Path(d),emit=lambda *a,**kw:None)
            with patch('kuavo_deploy.utils.precontact_entry.fk_positions',return_value=([0,0,1],[0,0,1])):
                with self.assertRaises(ValueError):select_live('multi',options,client,lambda:(Image.new('RGB',(100,100)),1.),lambda:None,lambda t:None,lambda:1.,lambda:1.,audit,[-1]*14,[1]*14)

    def test_motion_prefilter_excludes_large_transition_before_model(self):
        from .precontact_entry import feasible_candidates
        bank=self.bank();bank['candidates'][1]['target']=[3.]*14
        cfg=dict(open_threshold=.15,max_transition_delta=2.,motion=dict(duration=1.,max_velocity=.4,max_acceleration=.8))
        eligible,metrics=feasible_candidates(bank,[0.]*16,cfg)
        self.assertEqual([r['id'] for r in eligible['candidates']],['A'])
        self.assertFalse(metrics['B']['eligible']);self.assertGreater(metrics['B']['planned_seconds'],1.)

    def test_motion_prefilter_refuses_closed_hand_and_no_candidate(self):
        from .precontact_entry import feasible_candidates
        cfg=dict(open_threshold=.15,max_transition_delta=.01,motion=dict(duration=1.,max_velocity=.4,max_acceleration=.8))
        state=[0.]*16;state[7]=1.
        with self.assertRaises(ValueError):feasible_candidates(self.bank(),state,cfg)
        state=[1.]*16;state[7]=state[15]=0.
        with self.assertRaises(ValueError):feasible_candidates(self.bank(),state,cfg)

    def test_reviewed_build_uses_exact_frame_and_rejects_changed_source(self):
        import hashlib
        import pyarrow as pa
        import pyarrow.parquet as pq
        from .precontact_entry import make_bank
        with TemporaryDirectory() as d:
            root=Path(d);(root/'data').mkdir()
            source=root/'data'/'sample.parquet'
            records=[dict(episode_index=i,frame_index=3,timestamp=.3,**{'observation.state':[0.]*16}) for i in range(8)]
            pq.write_table(pa.Table.from_pylist(records),source)
            review=dict(skill='multi',status='visually_reviewed_preparation_frames',sources=[dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())],
                frames=[dict(id=chr(65+i),episode=i,frame=3,accepted=True,note='test fixture') for i in range(8)])
            path=root/'review.json';path.write_text(json.dumps(review))
            bank=make_bank(str(root),'multi',review_file=path)
            self.assertEqual(bank['schema'],2);self.assertEqual(bank['candidates'][3]['frame'],3)
            review['sources'][0]['sha256']='changed';path.write_text(json.dumps(review))
            with self.assertRaises(ValueError):make_bank(str(root),'multi',review_file=path)
