"""Dataset-derived measured entry candidates; no ROS/model initialization."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def operating_arm(skill):
    if skill in ('right', 'fallen'):
        return 'right'
    if skill in ('front', 'multi'):
        return 'left'
    raise ValueError('Unknown Recovery entry skill: '+str(skill))


def make_bank(dataset, skill, count=8, review_file=None):
    import pyarrow.parquet as pq
    arm=operating_arm(skill)
    files=sorted(Path(dataset).glob('data/**/*.parquet'))
    rows=[];sources=[]
    for path in files:
        sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        columns=['episode_index','frame_index','timestamp','observation.state']
        if skill=='fallen':columns.append('action')
        rows.extend(pq.read_table(path,columns=columns).to_pylist())
    if review_file is not None:
        review=json.loads(Path(review_file).read_text())
        if review.get('skill')!=skill or review.get('status')!='visually_reviewed_preparation_frames':
            raise ValueError('Require matching visual review manifest')
        if review.get('sources')!=sources:raise ValueError('Reviewed dataset source/hash mismatch')
        selected=[]
        for item in review['frames']:
            matches=[r for r in rows if int(r['episode_index'])==item['episode'] and int(r['frame_index'])==item['frame']]
            if len(matches)!=1 or item.get('accepted') is not True:raise ValueError('Unapproved/missing reviewed frame')
            r=matches[0];state=np.asarray(r['observation.state'],float)
            if state.shape!=(16,) or not np.isfinite(state).all() or max(abs(state[i]) for i in (7,15))>.15:
                raise ValueError('Reviewed frame must have finite state and both hands open')
            if skill=='fallen':
                action=np.asarray(r['action'],float)
                if action.shape!=(16,) or not np.isfinite(action).all() or max(abs(action[i]) for i in (7,15))>.15:
                    raise ValueError('Fallen entry must precede hand-closing commands')
                from .handover_entry import late_window
                episode=[row for row in rows if row['episode_index']==r['episode_index']]
                _,bounds=late_window(episode)
                if int(r['frame_index'])>=bounds['closing_frame']:raise ValueError('Fallen entry after first closure')
            selected.append(dict(id=item['id'],episode=int(r['episode_index']),frame=int(r['frame_index']),
                timestamp=float(r['timestamp']),target=state[:7].tolist()+state[8:15].tolist(),
                visual_review=item['note']))
            if skill=='fallen':
                selected[-1].update(first_closure_frame=bounds['closing_frame'],
                    reference_image=item['reference_image'],reference_sha256=item['reference_sha256'])
        if len(selected)!=count or [r['id'] for r in selected]!=list('ABCDEFGH')[:count]:raise ValueError('Reviewed bank requires ordered distinct IDs')
        if len({(r['episode'],r['frame']) for r in selected})!=count:raise ValueError('Duplicate reviewed frame')
        return dict(schema=2,skill=skill,operating_arm=arm,unit='radians',dataset=str(dataset),sources=sources,
            method='explicit visually reviewed measured preparation frames; no sampling or time-window fallback',
            review_file=str(Path(review_file).resolve()),review_sha256=hashlib.sha256(Path(review_file).read_bytes()).hexdigest(),
            limitations='Head/wrist still-image review supports conservative preparation, not exact first-contact timing or path clearance.',
            candidates=selected)
    candidates=[];windows=[]
    for ep in sorted({r['episode_index'] for r in rows}):
        group=sorted((r for r in rows if r['episode_index']==ep),key=lambda r:r['timestamp'])
        hand=15 if arm=='right' else 7
        closure=next((i for i in range(len(group)-2) if all(group[j]['observation.state'][hand]>=.5 for j in range(i,i+3))),None)
        if closure is None:continue
        t=float(group[closure]['timestamp'])
        # Conservative candidate window only; closure is not a visual contact annotation.
        selected=[r for r in group if t-4<=r['timestamp']<t-1 and max(abs(r['observation.state'][i]) for i in (7,15))<=.15]
        if not selected:continue
        q=np.asarray([r['observation.state'][:7]+r['observation.state'][8:15] for r in selected],float)
        if not np.isfinite(q).all():raise ValueError('Nonfinite dataset state')
        # One real medoid per episode prevents long episodes dominating the bank.
        index=int(np.argmin(np.sum((q-np.median(q,axis=0))**2,axis=1)))
        r=selected[index]
        candidates.append(dict(target=q[index].tolist(),episode=int(ep),frame=int(r['frame_index']),timestamp=float(r['timestamp'])))
        windows.append(dict(episode=int(ep),closure_timestamp=t,selected_frames=[int(r['frame_index']) for r in selected]))
    if len(candidates)<count:raise ValueError(f'Only {len(candidates)} usable episodes; need {count}')
    q=np.asarray([r['target'] for r in candidates]);scale=np.maximum(q.std(axis=0),.05);z=(q-q.mean(axis=0))/scale
    chosen=[int(np.argmin(np.sum(z*z,axis=1)))]
    while len(chosen)<count:
        distances=np.min(np.sum((z[:,None,:]-z[chosen][None,:,:])**2,axis=2),axis=1)
        distances[chosen]=-1;chosen.append(int(np.argmax(distances)))
    return dict(schema=1,skill=skill,unit='radians',dataset=str(dataset),sources=sources,
                method='episode-balanced measured medoids; farthest-point bank; closure-minus-4-to-1-seconds; both hands open',
                limitations='Closure-derived windows are heuristic precontact candidates, not visually verified contact labels or collision certificates.',
                windows=windows,candidates=[dict(id=chr(65+i),**candidates[j]) for i,j in enumerate(chosen)])


def fk_positions(urdf, q):
    """URDF origin/axis FK in base_link; end-frame origins, not calibrated grasp TCPs."""
    root=ET.parse(urdf).getroot();bychild={j.find('child').get('link'):j for j in root.findall('joint')}
    names=[f'zarm_{side}{i}_joint' for side in ('l','r') for i in range(1,8)]
    values=dict(zip(names,q));out=[]
    def rotation(axis,angle):
        axis=np.asarray(axis,float);axis/=np.linalg.norm(axis);x,y,z=axis
        k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        return np.eye(3)+np.sin(angle)*k+(1-np.cos(angle))*(k@k)
    for side in ('l','r'):
        chain=[];link=f'zarm_{side}7_end_effector'
        while link!='base_link':
            j=bychild[link];chain.append(j);link=j.find('parent').get('link')
        transform=np.eye(4)
        for j in reversed(chain):
            origin=j.find('origin');xyz=np.zeros(3);rpy=np.zeros(3)
            if origin is not None:
                xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
            step=np.eye(4);step[:3,3]=xyz
            step[:3,:3]=rotation([0,0,1],rpy[2])@rotation([0,1,0],rpy[1])@rotation([1,0,0],rpy[0]);transform=transform@step
            kind=j.get('type')
            if kind!='fixed':
                name=j.get('name')
                if name not in values:raise ValueError('Unspecified movable FK joint: '+name)
                axis=j.find('axis');axis=np.fromstring(axis.get('xyz','1 0 0') if axis is not None else '1 0 0',sep=' ')
                step=np.eye(4)
                if kind in ('revolute','continuous'):step[:3,:3]=rotation(axis,values[name])
                elif kind=='prismatic':step[:3,3]=axis*values[name]
                else:raise ValueError('Unsupported joint type')
                transform=transform@step
        out.append(transform[:3,3])
    return out


def overlay(image, bank, calibration, urdf, lower, upper):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    width,height=image.size
    if (width,height)!=(calibration['width'],calibration['height']):raise ValueError('Entry image dimensions differ from calibration; no implicit crop/resize')
    transform=np.asarray(calibration['base_from_color'],float)
    if transform.shape!=(4,4) or not np.isfinite(transform).all() or not np.allclose(transform[3],[0,0,0,1]) or not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-5):raise ValueError('Invalid camera transform')
    camera=np.linalg.inv(transform);canvas=image.copy();draw=ImageDraw.Draw(canvas);visible={};projections=[]
    font=None
    if bank['skill']=='fallen':
        try:font=ImageFont.truetype('DejaVuSans-Bold.ttf',20)
        except OSError:font=ImageFont.load_default()
    for row in bank['candidates']:
        q=np.asarray(row['target'],float)
        if q.shape!=(14,) or not np.isfinite(q).all() or np.any(q<lower) or np.any(q>upper):continue
        point=fk_positions(urdf,q)[1 if operating_arm(bank['skill'])=='right' else 0]
        xyz=(camera@np.r_[point,1])[:3]
        if xyz[2]<=0:continue
        uv=cv2.projectPoints(xyz.reshape(1,1,3),np.zeros(3),np.zeros(3),np.asarray(calibration['K'],float).reshape(3,3),np.asarray(calibration['D'],float))[0].reshape(2)
        if not np.isfinite(uv).all() or not (0<=uv[0]<width and 0<=uv[1]<height):continue
        # Reject overlapping markers rather than misrepresent indistinguishable choices.
        if bank['skill']!='fallen' and any(np.linalg.norm(uv-np.asarray(p['pixel']))<22 for p in projections):continue
        x,y=map(float,uv);label=np.array([x+7,y-12])
        if bank['skill']=='fallen':
            offsets=[(10,-24),(10,12),(-28,-24),(-28,12),(26,-44),(-44,-44),(26,32),(-44,32)]
            labels=[np.asarray(p['label_pixel']) for p in projections]
            label=max((np.clip(uv+off,[0,0],[width-22,height-26]) for off in offsets),
                      key=lambda p:min((np.linalg.norm(p-z) for z in labels),default=1e6))
            draw.line((x,y,float(label[0])+4,float(label[1])+5),fill='red',width=1)
        radius=4 if bank['skill']=='fallen' else 6
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill='red');draw.text(tuple(label),row['id'],font=font,fill='red',stroke_width=1,stroke_fill='white')
        visible[row['id']]=row;projections.append(dict(id=row['id'],pixel=uv.tolist(),xyz_base=np.asarray(point).tolist()))
        if bank['skill']=='fallen':projections[-1]['label_pixel']=label.tolist()
    if not visible:raise ValueError('No distinct visible entry candidate')
    return canvas,visible,projections


def choose(raw, visible):
    # No substring matching, whitespace repair or mean/bag fallback.
    if not isinstance(raw,str) or raw not in visible:raise ValueError('Invalid visual entry ID: '+repr(raw))
    return visible[raw]


def selection_image(canvas, visible, skill):
    """Fallen: current overlay above labelled historical posture examples, one request."""
    if skill!='fallen':return canvas
    if all(row.get('source')=='episode-balanced precontact ellipsoid' for row in visible.values()):
        return canvas  # Synthetic poses have no exact recorded reference image.
    from PIL import Image,ImageDraw
    import math
    width,height=canvas.size;tile_w=width//4;tile_h=round(tile_w*480/848)
    output=Image.new('RGB',(width,height+24+math.ceil(len(visible)/4)*(tile_h+22)),'white')
    output.paste(canvas,(0,0));draw=ImageDraw.Draw(output)
    draw.text((4,height+4),'RECORDED DEMONSTRATIONS BELOW - CURRENT SCENE ABOVE',fill='black')
    for i,(label,row) in enumerate(visible.items()):
        path=Path(row['reference_image'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['reference_sha256']:
            raise ValueError('Changed fallen reference image during selection')
        x=(i%4)*tile_w;y=height+24+(i//4)*(tile_h+22)
        with Image.open(path) as image:output.paste(image.convert('RGB').resize((tile_w,tile_h)),(x,y))
        draw.text((x+4,y+tile_h+3),label+' DEMO pregrasp',fill='black')
    return output


def selection_prompt(skill, visible, motion_metrics):
    right=operating_arm(skill)=='right'
    if skill=='fallen' and all(row.get('source')=='episode-balanced precontact ellipsoid' for row in visible.values()):
        heights={key:round(row['right_xyz'][2],3) for key,row in visible.items()}
        return ('Inspect this ONE CURRENT image. Choose a RIGHT-hand precontact entry for recovering the fallen bottle on the white table. '
                'Red DOTS project candidate right end-frame origins; letters can be offset and joined to the actual dot by a leader line. '
                'Use the DOT position, not the letter position. Compare the bottle body position and long-axis direction with these approach locations and their heights. '
                'Candidates are sampled from a joint distribution of human-marked precontact demonstration windows; they are preparation poses before grasping/dragging, not fingertip contact targets. '
                'These are end-frame origins, not calibrated grasp TCPs; the closest point to the bottle center is not automatically best. '
                'Do not rank by smallest motion from the current robot pose. Do not assume a fixed wrist orientation from a 2D dot. '
                'Ignore operators and distinguish the bottle from black hands and silver arms. Partial occlusion alone is not evidence that a hand holds the bottle. '
                'Right end-frame heights in robot base frame, meters: '+json.dumps(heights)+'. '
                'No collision clearance is certified by these markers. If the fallen bottle or an appropriate approach is unclear, return X. '
                'Return ONLY one available letter: '+','.join(visible)+', or X. No explanation.')
    if skill=='fallen':
        target=('Select the initial RIGHT-HAND preparation posture for recovery of the bottle lying on the white table. '
                'The TOP panel is the ONLY CURRENT scene; red letters and leader lines mark candidate RIGHT end-effector origins. '
                'BOTTOM panels are labelled RECORDED demonstrations of those exact candidate postures, not current bottle locations. '
                'Use the current bottle BODY position and long-axis direction, together with the recorded right-hand approach posture. '
                'Choose a candidate that leaves the right hand in a suitable approach placement BEFORE grasping or dragging. '
                'Preserve the appropriate wrist/hand approach relation shown in its demonstration; consider left-hand posture too. '
                'Do not choose a point just because it is closest to the bottle center: these are end-frame origins, not grasp TCPs or fingertips. '
                'Ignore operators, baskets, arms and hands as target objects. If the intended fallen bottle or a suitable posture is unclear, return X. ')
    else:
        target=(f'Choose a pre-contact entry pose for Kuavo {skill} recovery. Red letters mark projected '+
                ('RIGHT' if right else 'LEFT')+' end-effector origins on THIS current image. '+
                {'front':'Target the parcel in the lower front area near the robot; recover it onto the yellow platform.',
                 'multi':'Target the left parcel among multiple parcels on the yellow platform; move it to the left supply area.',
                 'right':'Target the parcel whose main body rests on the white table immediately right of the yellow platform; recover it onto the platform.'}[skill]+
                ' Select a preparation location before approaching the parcel; do not choose an apparent contact point merely because it is closest. ')
    return (target+'Among similarly appropriate choices prefer smaller motion of both arms, especially the non-operating arm. '+
            'The supplied motion scores estimate joint movement only, not collision clearance. '+
            'Markers are candidate positions, not '+('objects' if skill=='fallen' else 'parcels')+' or proof of collision clearance. Ignore human operators. '+
            'Motion information (seconds/radians): '+json.dumps({k:dict(time=round(v['planned_seconds'],2),other_arm=round(v['other_arm_l2_rad'],2)) for k,v in motion_metrics.items() if k in visible})+'. '+
            'Return ONLY one available letter: '+','.join(visible)+', or X if none is appropriate. No explanation.')


def main():
    import argparse
    p=argparse.ArgumentParser(description='Offline candidate preparation only; no ROS, model or robot')
    p.add_argument('--dataset',required=True);p.add_argument('--skill',choices=['front','multi','right','fallen'],required=True);p.add_argument('--output',required=True);p.add_argument('--review-file')
    a=p.parse_args();bank=make_bank(a.dataset,a.skill,review_file=a.review_file);Path(a.output).write_text(json.dumps(bank,indent=2));print(f"{a.skill}: {len(bank['candidates'])} candidates, {len({r['episode'] for r in bank['candidates']})} episodes -> {a.output}")



def validate_options(options, expected_skills=None):
    for key in ('camera_file','urdf'):
        if not Path(options[key]).is_file():raise ValueError('Missing visual entry file: '+options[key])
    camera=json.loads(Path(options['camera_file']).read_text())
    if camera.get('robot_model')!='biped_s49' or camera.get('head_command_deg')!=[0,25]:
        raise ValueError('Entry projection requires the confirmed shared s49/head25 setup')
    expected=set(expected_skills) if expected_skills is not None else {'front','multi','right'}
    if not expected or set(options['banks'])!=expected:raise ValueError('Entry banks must match configured Recovery skills')
    for skill,path in options['banks'].items():
        bank=json.loads(Path(path).read_text())
        arm=operating_arm(skill)
        if skill=='fallen' and (not options.get('require_visual_review') or bank.get('operating_arm')!=arm):
            raise ValueError('Fallen entry requires reviewed right-arm candidates')
        if skill=='fallen' and bank.get('schema')==3:
            from .handover_entry_distribution import validate
            validate(bank)
            continue
        if bank.get('skill')!=skill or bank.get('unit')!='radians' or len(bank.get('candidates',[]))!=8:raise ValueError('Invalid bank for '+skill)
        if [r['id'] for r in bank['candidates']]!=list('ABCDEFGH'):raise ValueError('Invalid candidate IDs')
        if options.get('require_visual_review',False):
            review_path=Path(bank.get('review_file','missing'))
            if bank.get('schema')!=2 or not review_path.is_file() or hashlib.sha256(review_path.read_bytes()).hexdigest()!=bank.get('review_sha256'):
                raise ValueError('Unreviewed or modified entry review: '+skill)
        q=np.asarray([r['target'] for r in bank['candidates']],float)
        if q.shape!=(8,14) or not np.isfinite(q).all():raise ValueError('Invalid candidate joint values')
        if options.get('require_visual_review',False):
            review=json.loads(review_path.read_text())
            if review.get('skill')!=skill or review.get('status')!='visually_reviewed_preparation_frames':raise ValueError('Invalid visual review')
            if skill=='fallen':
                if bank.get('sources')!=review.get('sources'):raise ValueError('Fallen entry source audit mismatch')
                for source in bank['sources']:
                    p=Path(source['path'])
                    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=source['sha256']:
                        raise ValueError('Fallen entry dataset changed after review')
            approved={r['id']:r for r in review['frames'] if r.get('accepted') is True}
            for row in bank['candidates']:
                item=approved.get(row['id'],{})
                digest=hashlib.sha256(json.dumps(row['target'],separators=(',',':')).encode()).hexdigest()
                if item.get('episode')!=row['episode'] or item.get('frame')!=row['frame'] or item.get('target_sha256')!=digest:
                    raise ValueError('Entry target differs from reviewed frame')
                if skill=='fallen':
                    image=Path(row.get('reference_image','missing'))
                    if (not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest()!=row.get('reference_sha256')
                            or item.get('reference_image')!=str(image) or item.get('reference_sha256')!=row.get('reference_sha256')):
                        raise ValueError('Missing or changed fallen entry reference image')
    timeout=options.get('selection_timeout',10.)
    if not isinstance(timeout,(float,int)) or not np.isfinite(timeout) or timeout<=0:raise ValueError('Invalid entry selection timeout')
    age=options.get('max_selection_image_age',3.)
    if not isinstance(age,(float,int)) or not np.isfinite(age) or age<=0:raise ValueError('Invalid selection image age')


def feasible_candidates(bank, state, config):
    state=np.asarray(state,float)
    if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid measured entry state')
    if bank['skill']=='fallen':
        from .handover_entry import check_entry_grippers
        check_entry_grippers(state,config['open_threshold'])
    elif max(abs(state[i]) for i in (7,15))>config['open_threshold']:
        raise ValueError('Entry selection requires open hands')
    q=np.r_[state[:7],state[8:15]];eligible=[];metrics={}
    right=operating_arm(bank['skill'])=='right'
    moving=slice(7,14) if right else slice(0,7)
    other=slice(0,7) if right else slice(7,14)
    for row in bank['candidates']:
        target=np.asarray(row['target'],float)
        if target.shape!=(14,) or not np.isfinite(target).all():raise ValueError('Invalid candidate target')
        delta=np.abs(target-q);worst=float(delta.max());m=config['motion']
        feasible=worst<=config['max_transition_delta']
        metrics[row['id']]=dict(eligible=feasible,max_joint_delta_rad=worst,
            operating_arm_l2_rad=float(np.linalg.norm(delta[moving])),
            other_arm_l2_rad=float(np.linalg.norm(delta[other])),
            planned_seconds=max(m['duration'],1.875*worst/m['max_velocity'],float(np.sqrt(5.774*worst/m['max_acceleration']))))
        if feasible:eligible.append(row)
    if not eligible:raise ValueError('No entry candidate satisfies current-pose displacement bound')
    return dict(bank,candidates=eligible),metrics


def select_live(skill, options, client, image_source, check, wait, clock, ros_now, audit, lower, upper, read_state=None, motion_config=None):
    """Read latest frame each attempt; no commands and no fallback on failure."""
    from urllib.error import HTTPError
    bank=json.loads(Path(options['banks'][skill]).read_text())
    calibration=json.loads(Path(options['camera_file']).read_text())
    if skill=='fallen' and bank.get('schema')==3:
        from .handover_entry_distribution import candidates,validate
        validate(bank)  # Recheck if assets/data changed after the initial preflight.
        bank=candidates(bank,options['urdf'],lower,upper,calibration=calibration)
        audit.emit('entry_distribution_candidates',skill=skill,method=bank['method'],sampling=bank['sampling'],
                   candidates=bank['candidates'],spacing=bank['candidate_spacing'],
                   total_selected=bank['total_selected'],episode_count=bank['episode_count'])
    audit.emit('entry_projection_contract',skill=skill,operating_arm=operating_arm(skill),
               camera_file=options['camera_file'],urdf=options['urdf'],
               configured_head_deg=calibration.get('head_command_deg'),calibration_status=calibration.get('calibration_status'),
               note='Configured model-based projection; no runtime head-pose measurement or collision certificate')
    deadline=clock()+options.get('selection_timeout',10.);attempt=0
    while clock()<deadline:
        check();image,stamp=image_source();attempt+=1
        eligible=bank
        motion_metrics={}
        if read_state is not None:
            eligible,motion_metrics=feasible_candidates(bank,read_state(),motion_config)
            audit.emit('entry_motion_prefilter',skill=skill,metrics=motion_metrics,eligible=[r['id'] for r in eligible['candidates']])
        canvas,visible,projection=overlay(image,eligible,calibration,options['urdf'],lower,upper)
        prefix=f'entry_{skill}_{int(stamp*1e9)}_{attempt}'
        if skill=='fallen':image.save(audit.directory/(prefix+'_current.png'))
        model_image=selection_image(canvas,visible,skill)
        model_image.save(audit.directory/(prefix+'.png'))
        prompt=selection_prompt(skill,visible,motion_metrics)
        try:
            raw,timing=client.generate_raw(model_image,prompt,max_new_tokens=1,before_generate=check)
        except HTTPError as exc:
            if exc.code!=409:raise
            audit.emit('entry_selection_busy',skill=skill,attempt=attempt);wait(.1);continue
        check()
        parsed=raw.strip() if skill=='fallen' and isinstance(raw,str) else raw
        audit.emit('entry_visual_response',skill=skill,raw=raw,timing=timing,image_stamp=stamp,
                   parsed=parsed,image_file=prefix+'.png',
                   current_image_file=prefix+'_current.png' if skill=='fallen' else prefix+'.png',
                   projections=projection,prompt=prompt)
        if clock()>deadline:raise TimeoutError('Entry selection exceeded deadline')
        if not -.05<=ros_now()-stamp<=options.get('max_selection_image_age',3.):
            audit.emit('entry_selection_stale',skill=skill,image_stamp=stamp);continue
        # Auxiliary letter selection may include surrounding whitespace; main scene labels remain strict.
        if parsed=='X':
            audit.emit('entry_visual_rejected',skill=skill,reason='No suitable visible preparation candidate')
            raise ValueError('VLM rejected all entry candidates; no motion or fallback')
        row=choose(parsed,visible)
        reference=dict(target=row['target'],source=('dataset precontact joint distribution' if bank.get('schema')==3 else 'dataset measured precontact candidate'),candidate=row,
                       dataset=bank['dataset'],image_stamp=stamp,skill=skill)
        audit.emit('entry_visual_selected',**reference)
        return reference
    raise TimeoutError('No fresh valid visual entry selection; no fallback')


if __name__ == "__main__":
    main()
